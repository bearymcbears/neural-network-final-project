// RESOURCES https://www.youtube.com/watch?v=hfMk-kjRv4c&t=652s

#include "NeuralNetwork.h"
#include "Activation.h"
#include "File.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <raylib.h>

// builds one layer with count# of nodes and inputs as starting weights
// lev says to use mersenne twister for the random numbers
Layer makeLayer(int count, int inputs, std::mt19937& rng, double (*activation)(double)) {
	std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / inputs));// random starting weights scaled for ReLU so the signal doesnt blow up or die out
	std::vector<Node> nodes(count);

	for (Node& node : nodes) {
		node.weightsIn.resize(inputs);
		for (double& w : node.weightsIn) {
			w = dist(rng);
		}
		node.bias = 0.01; // small positive value so relu actiavtes at start
		node.weightGradient.assign(inputs, 0.0);
		node.totalWeightGradient.assign(inputs, 0.0);
		node.biasGradient = 0.0;
		node.totalBiasGradient = 0.0;
		node.activation = activation;
	}
	return Layer(nodes);
}

// what the network guessed
int argmax(const std::vector<double>& values) {
	return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

// how good it is guessing percent, not loss
double accuracy(NeuralNetwork& network, const std::vector<MnistImage>& data) {
	int correct = 0;
	for (const MnistImage& img : data) {
		if (argmax(network.calculateOuput(img.image)) == argmax(img.label)) {
			correct++;
		}
	}
	return static_cast<double>(correct) / data.size();
}

// draws a line on the 28x28 grid with soft gray edges like MNIST digits have, 0 is black and 1 is white
void drawStroke(std::vector<double>& canvas, Vector2 from, Vector2 to, float radius) {
	float dx = to.x - from.x;
	float dy = to.y - from.y;
	float lengthSquared = dx * dx + dy * dy;

	for (int row = 0; row < 28; row++) {
		for (int col = 0; col < 28; col++) {
			float x = col + 0.5f; // middle of the pixel
			float y = row + 0.5f;

			// closest point on the line, t is how far along it is from 0 to 1
			float t = 0;
			if (lengthSquared > 0) {
				t = std::clamp(((x - from.x) * dx + (y - from.y) * dy) / lengthSquared, 0.0f, 1.0f);
			}
			float distance = std::hypot(x - (from.x + t * dx), y - (from.y + t * dy));

			// white inside the brush, fades to black over one pixel at the edge
			double brightness = std::clamp(radius + 0.5f - distance, 0.0f, 1.0f);
			double& pixel = canvas[row * 28 + col];
			pixel = std::max(pixel, brightness); // max so going over a line again doesnt darken it
		}
	}
}

std::vector<double> centerDrawing(const std::vector<double>& drawing) {
	int top = -1, bottom = -1, left = -1, right = -1;

	//this is the same as before basically find the binding box
	for (int i = 0; i < 28; i++) {
		bool rowEmpty = true;
		bool colEmpty = true;
		for (int j = 0; j < 28; j++) {
			if (drawing[i * 28 + j] > 0.1) {
				rowEmpty = false;
			}
			if (drawing[j * 28 + i] > 0.1) {
				colEmpty = false;
			}
		}

		if (!rowEmpty) {
			if (top == -1) top = i;
			bottom = i;
		}
		if (!colEmpty) {
			if (left == -1) left = i;
			right = i;
		}
	}

	if (top == -1) {
		return drawing; // nothing drawn
	}

	//the actuakl MNIST digits arew in a 20 by 20 matriox centered so befor ethe coe woudlnt wotk
	int cropHeight = bottom - top + 1;
	int cropWidth = right - left + 1;
	double scale = 20.0 / std::max(cropHeight, cropWidth);

	int newHeight = std::max(1, (int)std::round(cropHeight * scale));
	int newWidth = std::max(1, (int)std::round(cropWidth * scale));

	std::vector<double> scaled(newHeight * newWidth, 0.0);
	for (int row = 0; row < newHeight; row++) {
		for (int col = 0; col < newWidth; col++) {
			// go back to reality ohg there goes gravity
			double srcRow = (row + 0.5) / scale - 0.5 + top;
			double srcCol = (col + 0.5) / scale - 0.5 + left;

			int r0 = std::clamp((int)std::floor(srcRow), top, bottom);
			int r1 = std::clamp(r0 + 1, top, bottom);
			int c0 = std::clamp((int)std::floor(srcCol), left, right);
			int c1 = std::clamp(c0 + 1, left, right);

			double dr = srcRow - std::floor(srcRow);
			double dc = srcCol - std::floor(srcCol);

			double val = (1.0 - dr) * (1.0 - dc) * drawing[r0 * 28 + c0]
				+ (1.0 - dr) * dc * drawing[r0 * 28 + c1]
				+ dr * (1.0 - dc) * drawing[r1 * 28 + c0]
				+ dr * dc * drawing[r1 * 28 + c1];

			scaled[row * newWidth + col] = val;
		}
	}

	//I stole this its supposed to caclulate center of gravity https://stackoverflow.com/questions/74512039/how-can-i-centre-detect-the-digits-for-mnist-handwritten-digit-prediction
	//I also used gemini for some of this the training code was us but out post processing was bad 
	double totalMass = 0.0;
	double sumRow = 0.0;
	double sumCol = 0.0;

	for (int row = 0; row < newHeight; row++) {
		for (int col = 0; col < newWidth; col++) {
			double mass = scaled[row * newWidth + col];
			totalMass += mass;
			sumRow += row * mass;
			sumCol += col * mass;
		}
	}

	double centerRow = sumRow / totalMass;
	double centerCol = sumCol / totalMass;

	//shift ont da 28 by 28 drawing
	int newTop = (int)std::round(13.5 - centerRow);
	int newLeft = (int)std::round(13.5 - centerCol);

	std::vector<double> centered(drawing.size(), 0.0);
	for (int row = 0; row < newHeight; row++) {
		for (int col = 0; col < newWidth; col++) {
			int destRow = row + newTop;
			int destCol = col + newLeft;

			if (destRow >= 0 && destRow < 28 && destCol >= 0 && destCol < 28) {
				centered[destRow * 28 + destCol] = scaled[row * newWidth + col];
			}
		}
	}

	return centered;
}

int main(int argc, char* argv[]) {
	//std::string dir = argc > 1 ? argv[1] : "Resource/";
	//if (dir.back() != '/' && dir.back() != '\\') {
	//	dir += '/';
	//}

	constexpr int INPUTS = 28 * 28;
	constexpr int HIDDEN = 128;
	constexpr int HIDDEN2 = 64;
	constexpr int OUTPUTS = 10;
	constexpr int BATCH_SIZE = 32;

	constexpr double LEARNING_RATE = 0.0001;

	//std::cout << "Loading MNIST from " << dir << "\n";
	//std::vector<MnistImage> trainSet = loadImage(dir + "TrainingData/train-images.idx3-ubyte", dir + "TrainingData/train-labels.idx1-ubyte");
	//std::vector<MnistImage> testSet = loadImage(dir + "TestData/t10k-images.idx3-ubyte", dir + "TestData/t10k-labels.idx1-ubyte");
	//if (trainSet.empty() || testSet.empty()) {
	//	std::cerr << "\nCouldn't load MNIST, check the folder path\n";
	//	return 1;
	//}
	//std::cout << trainSet.size() << " training images, " << testSet.size() << " test images\n";

	std::mt19937 rng(103); 
	NeuralNetwork network({ makeLayer(HIDDEN, INPUTS, rng,AccFunc::ReLU),makeLayer(HIDDEN2, HIDDEN, rng,AccFunc::ReLU), makeLayer(OUTPUTS, HIDDEN2, rng,AccFunc::identity) });//the every layer is relu but the last one which is a new identity activation since we accidnetly left it as a purely relu function but negative percetns should be allowed pure relu kinda ruins the functions outputs and stops a whole input space also i made it bigger to fit the size i done remember where i saw the 128 64 10 but it worked well before.

	//if (std::ifstream("network.txt").is_open()) {
	//	if (network.loadNetwork() == 0) {
	//		std::cout << "Loaded network from network.txt\n";
	//	}
	//	else {
	//		std::cout << "Starting with a new network, network.txt gets overwritten after the first epoch\n";
	//	}
	//}

	//std::cout << "Test accuracy before training: " << accuracy(network, testSet) * 100 << "%\n";

	//std::vector<int> order(trainSet.size());
	//std::iota(order.begin(), order.end(), 0);

	//// trains forever, one epoch is one pass through all the training images
	//// stop it with ctrl+c or by closing the window
	//std::cout << "Training until stopped (ctrl+c to stop)\n";
	//int epoch = 0;
	//while (true) {
	//	epoch++;
	//	std::shuffle(order.begin(), order.end(), rng); // randomized order so epoch batch differs

	//	for (size_t start = 0; start < order.size(); start += BATCH_SIZE) {
	//		size_t end = std::min(start + BATCH_SIZE, order.size());

	//		std::vector<std::vector<double>> inputs;
	//		std::vector<std::vector<double>> expected;
	//		for (size_t i = start; i < end; i++) {
	//			inputs.push_back(trainSet[order[i]].image);
	//			expected.push_back(trainSet[order[i]].label);
	//		}

	//		network.train(&inputs, &expected, LEARNING_RATE);

	//		size_t batchNum = start / BATCH_SIZE;
	//		if (batchNum % 200 == 0) {
	//			std::cout << "  epoch " << epoch << ", batch " << batchNum << ", loss " << network.calculateLoss(inputs[0], expected[0]) << "\n";
	//		}
	//	}

	//	std::cout << "Epoch " << epoch << " test accuracy: " << accuracy(network, testSet) * 100 << "%\n";
	//	network.saveNetwork();
	//}

	bool networkLoaded = network.loadNetwork() == 0; // uses the weights saved from training

	int screenWidth = 1920;
	int screenHeight = 1080;

	InitWindow(screenWidth, screenHeight, "number recognizer");
	int canvasSize = GetScreenHeight();
	Rectangle canvasArea = { 0, 0, (float)canvasSize, (float)canvasSize };
	constexpr int CANVAS_PIXELS = 28; // same size as an MNIST image, gets stretched to canvasArea on screen
	std::vector<double> canvas(CANVAS_PIXELS * CANVAS_PIXELS, 0.0); // the drawing, same format as loadImage gives

	const float screenToCanvas = (float)CANVAS_PIXELS / canvasSize;
	constexpr float BRUSH_RADIUS = 1.0f; 
	Vector2 lastMouse = GetMousePosition();
	constexpr float BUTTON_MARGIN = 40.0f;
	constexpr int BUTTON_FONT = 40;
	const char* clearText = "Clear drawing";
	Rectangle clearButton = { canvasSize + BUTTON_MARGIN, BUTTON_MARGIN, screenWidth - canvasSize - BUTTON_MARGIN * 2, 80 };

	bool drawing = false;
	std::vector<double> input(CANVAS_PIXELS * CANVAS_PIXELS, 0.0); // the drawing as network input, updated after every stroke
	int guess = -1; // -1 means nothing is drawn yet

	while (!WindowShouldClose()) {
		Vector2 mouse = GetMousePosition();
		if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
			lastMouse = mouse; 
			drawing = CheckCollisionPointRec(mouse, canvasArea);
			if (CheckCollisionPointRec(mouse, clearButton)) {
				canvas.assign(canvas.size(), 0.0);
				input = canvas;
				guess = -1;
			}
		}
		if (drawing && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
			Vector2 from = { lastMouse.x * screenToCanvas, lastMouse.y * screenToCanvas };
			Vector2 to = { mouse.x * screenToCanvas, mouse.y * screenToCanvas };
			drawStroke(canvas, from, to, BRUSH_RADIUS);
		}
		if (drawing && IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
			input = centerDrawing(canvas);
			if (networkLoaded) {
				guess = argmax(network.calculateOuput(input));
			}
		}
		lastMouse = mouse;

		BeginDrawing();
		ClearBackground(DARKGRAY); 
		for (int row = 0; row < CANVAS_PIXELS; row++) {
			for (int col = 0; col < CANVAS_PIXELS; col++) {
				// the edges are rounded to whole screen pixels so there are no gaps between squares
				int x = col * canvasSize / CANVAS_PIXELS;
				int y = row * canvasSize / CANVAS_PIXELS;
				int width = (col + 1) * canvasSize / CANVAS_PIXELS - x;
				int height = (row + 1) * canvasSize / CANVAS_PIXELS - y;
				unsigned char gray = (unsigned char)(canvas[row * CANVAS_PIXELS + col] * 255);
				DrawRectangle(x, y, width, height, Color{ gray, gray, gray, 255 });
			}
		}

		DrawRectangleRec(clearButton, CheckCollisionPointRec(mouse, clearButton) ? LIGHTGRAY : GRAY);
		int textX = (int)(clearButton.x + (clearButton.width - MeasureText(clearText, BUTTON_FONT)) / 2);
		int textY = (int)(clearButton.y + (clearButton.height - BUTTON_FONT) / 2);
		DrawText(clearText, textX, textY, BUTTON_FONT, BLACK);

		int guessX = (int)clearButton.x;
		int guessY = (int)(clearButton.y + clearButton.height + BUTTON_MARGIN);
		if (!networkLoaded) {
			DrawText("Couldn't load network.txt", guessX, guessY, BUTTON_FONT, RED);
		}
		else if (guess == -1) {
			DrawText("Draw a digit from 0 to 9", guessX, guessY, BUTTON_FONT, WHITE);
		}
		else {
			DrawText("My guess:", guessX, guessY, BUTTON_FONT, WHITE);
			DrawText(TextFormat("%d", guess), guessX, guessY + BUTTON_FONT * 2, 400, WHITE);
		}

		EndDrawing();
	}
	CloseWindow();

	return 0;
}
