# CUDA Matrix Operations

This project implements a collection of dense matrix operations using CUDA for GPU acceleration. It provides an interactive commandline interface through which a user can create, manipulate, and benchmark matrices. The source code illustrates several fundamental GPU programming techniques.

## Features

Basic arithmetic: addition, subtraction, multiplication (GPU and CPU versions)
Matrix transpose (GPU)
Determinant of a square matrix (CPU, Gaussian elimination)
Matrix inverse (CPU, Gauss–Jordan elimination)
Random matrix generation on the GPU (uniform distribution)
File I/O (text format)
Performance comparison between GPU and CPU multiplication
Interactive menu with options to create matrices manually, randomly, or from file

## Prerequisites
NVIDIA GPU with Compute Capability 3.0 or higher
CUDA Toolkit (tested with version 11.x)
C compiler and standard C library
POSIX system (for `clock_gettime` in the benchmark)

## Building

Compile the program with `nvcc`:

```bash
nvcc matrix_cuda.cu -O3 -o matrix_cuda 
```

## Usage

After launching, an interactive menu is displayed:

```
1 Ввести матрицу вручную
2 Случайная матрица на gpu
3 Загрузить из файла
4 Показать
5 Сохранить
6 Сложение на gpu
7 Вычитание на gpu
8 Умножение на gpu
9 Транспонирование на gpu
10 Детерминант
11 Обратная матрица
12 Освободить
13 gpu vs cpu бенчмарк умножения
0 Выход
```

You first create a matrix. Then you can perform operations on it. For binary operations you are prompted to supply a second matrix, again by manual entry, random generation, or file load. All operations that run on the GPU are clearly indicated.

This code is provided as a learning example. You are free to use, modify, and distribute it under the terms of the MIT License.
