#pragma once
#ifndef FILE_H
#define FILE_H
#include"MnistImage.h"
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <cstdint>//for std::uitn8 so i can have specific sized integers since the MNIST database is formatted speciifcally
//MNIST source https://github.com/cvdfoundation/mnist

//sorce https://www.geeksforgeeks.org/cpp/how-to-read-from-a-file-in-cpp/ the rest are functions foubnd from gemini
inline std::vector<MnistImage> loadImage(const std::string& imagePath,const std::string& labelPath){

    std::ifstream imageStream(imagePath, std::ios::binary);//opens in binary mode
    std::ifstream labelStream(labelPath, std::ios::binary);

    std::vector<MnistImage> images;


    if (!imageStream.is_open()|| !labelStream.is_open() ) {
        std::cerr << "Error opening the file!";//just a cout that isnt bfrerd its usually used for errors which is why the examplenused it but im not sneding it to any log file so itll just be in the terminal
        return images;
    }


    imageStream.seekg(16);//skps the first 16 bytes cuz its length data andf mahiv number
    labelStream.seekg(8);//skips the frst 8 bytes

    //[pixels are left to rihght asa 1 byte grayscale top to bottom so i use 8 bit unsigned ints 


    constexpr int IMAGE_ARRAY_SIZE = 28 * 28;

  
    std::vector<uint8_t> pixelBuffer(IMAGE_ARRAY_SIZE);//temp 8 bit ints for loading poirposes
    uint8_t labelByte = 0;

    while(imageStream.read((char*)pixelBuffer.data(),IMAGE_ARRAY_SIZE)&&labelStream.read((char*)&labelByte, 1)){
        MnistImage current;

        for (uint8_t pixel : pixelBuffer) {
            current.image.push_back(static_cast<double>(pixel) / 255.0);//cast the integer data to a nomrarlzief double for the NN
        }

       
        current.label.assign(10, 0.0);//initialize the 10 elements as 0
        if (labelByte < 10) {
            current.label[labelByte] = 1.0;
        }
        images.push_back(std::move(current));//you can use move semantics here since the struct is just vectors just awya to load image faster without recopying everything thpopugh our code is already pretty inefficient might as well ig
    }
    return images;


}

#endif