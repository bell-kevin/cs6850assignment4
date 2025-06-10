#include <print>
#include <chrono>
#include "immintrin.h"
#include <string>

using std::print;
using std::println;

void printVectorFloat(__m512 v, std::string name)
{
#if defined (__GNUC__)
    float* temp = (float*)aligned_alloc(64, sizeof(float) * 16);
#elif defined (_MSC_VER)
    float* temp = (float*)_aligned_malloc(sizeof(float) * 16, 64);
#endif
    _mm512_store_ps(temp, v);
    print("The vector called {} contains: ", name.c_str());
    for (int i = 0; i < 16; i++)
    {
        print("{:.3f} ", temp[i]);
    }
    println();
#if defined (__GNUC__)
    free(temp);
#elif defined (_MSC_VER)
    _aligned_free(temp);
#endif
}

using std::print;
using std::println;

template <typename T>
class Matrix {
public:
    Matrix(const int rows, const int cols);
    T& operator()(const int i, const int j) const;
    unsigned int rows{ 0 };  // m
    unsigned int cols{ 0 };  // n (force this to be a multiple of 16)
    T* data{nullptr};
};

template <typename T>
Matrix<T>::Matrix(const int rows, const int cols) {
    data = (T*)aligned_alloc(64, rows * cols * sizeof(float));
    this->rows = rows;
    this->cols = cols;
}

template <typename T>
inline T& Matrix<T>::operator()(const int i, const int j) const {
    //println("The index is {}", (i*cols+j));
    return data[i*cols+j];
}

template <typename T>
void mult(const Matrix<T>& c, const Matrix<T>& a, const Matrix<T>& b){
    if (a.cols != b.rows) {
        println("Error, dimension don't match");
        return;
    }
    for (int i = 0; i < a.rows; i++) {
        for (int j = 0; j < b.cols; j++) {
            T ctemp[1] = {0.0};
            #pragma GCC ivdep
            for (int k = 0; k < a.cols; k++) {
                ctemp[0] += a(i, k) * b(k,j);
            }
            c(i,j) = ctemp[0];
        }
    }
}

// Manual ILP=2 version from the assignment
template <typename T>
void mult2Cols(const Matrix<T>& c, const Matrix<T>& a, const Matrix<T>& b){
    if (a.cols != b.rows) {
        printf("Error, dimension don't match\n");
        return;
    }
    for (int i = 0; i < a.rows; i++) {
        for (int j = 0; j < b.cols; j+=2) {
            T ctemp[2] = {0.0, 0.0};
            for (int k = 0; k < a.cols; k++) {
                ctemp[0] += a(i,k) * b(k,j + 0);
                ctemp[1] += a(i,k) * b(k,j + 1);
            }
            c(i,j+0) = ctemp[0];
            c(i,j+1) = ctemp[1];
        }
    }
}

int main() {
    const int M = 2048;
    Matrix<float> A(M, M);
    Matrix<float> B(M, M);
    Matrix<float> C(M, M);
    for (int i = 0; i < M * M; i++) {
        A(i/M, i%M) = 1.0;
        B(i/M, i%M) = 1.0;
        C(i/M, i%M) = 0.0;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    mult(C, A, B);  // call mult2Cols here instead to test ILP=2
    auto t2 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> fp_ms = t2 - t1;
    println("Wall time: {:.3f} s", (fp_ms.count()/1000.0));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            if (C(i,j) != (float)M) {
                println("Error at [{}, {}], ", i, j);
                exit(1);
            }
        }
    }
    println("If you got here, the program didn't crash");
    println("The value at 3, 12 is: {:.3f}\n", A(3,12));
    return C(0,0);
}
