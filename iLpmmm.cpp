#include <fmt/format.h>
#include <fmt/core.h>
#include <chrono>
#include "immintrin.h"
#include <string>

template <typename... Args>
void print(fmt::format_string<Args...> fmt_str, Args&&... args) {
    fmt::print(fmt_str, std::forward<Args>(args)...);
}

inline void println() { fmt::print("\n"); }

template <typename... Args>
void println(fmt::format_string<Args...> fmt_str, Args&&... args) {
    fmt::print(fmt_str, std::forward<Args>(args)...);
    fmt::print("\n");
}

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

// Generic ILP version used to implement ILP=4, 8, and 16
template <typename T, int ILP>
void multILP(const Matrix<T>& c, const Matrix<T>& a, const Matrix<T>& b){
    static_assert(ILP > 0, "ILP must be positive");
    if (a.cols != b.rows) {
        println("Error, dimension don't match");
        return;
    }
    for (int i = 0; i < a.rows; i++) {
        for (int j = 0; j < b.cols; j += ILP) {
            T ctemp[ILP] = {0};
            for (int k = 0; k < a.cols; k++) {
                for (int r = 0; r < ILP; r++) {
                    ctemp[r] += a(i,k) * b(k, j + r);
                }
            }
            for (int r = 0; r < ILP; r++) {
                c(i, j + r) = ctemp[r];
            }
        }
    }
}

// Convenience wrappers for specific ILP levels
template <typename T>
inline void mult4Cols(const Matrix<T>& c, const Matrix<T>& a, const Matrix<T>& b){
    multILP<T,4>(c,a,b);
}

template <typename T>
inline void mult8Cols(const Matrix<T>& c, const Matrix<T>& a, const Matrix<T>& b){
    multILP<T,8>(c,a,b);
}

template <typename T>
inline void mult16Cols(const Matrix<T>& c, const Matrix<T>& a, const Matrix<T>& b){
    multILP<T,16>(c,a,b);
}

// 512-bit vectorized version without ILP
inline void mult512(Matrix<float> const& c,
                    Matrix<float> const& a,
                    Matrix<float> const& b) {
    if (a.cols != b.rows) {
        println("Error, dimension don't match");
        return;
    }
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < b.cols; j += 16) {
            __m512 cvec = _mm512_setzero_ps();
            const float* ap = &a(i,0);
            const float* const aend = ap + a.cols;
            const float* bp = &b(0,j);
            while (ap < aend) {
                __m512 avec = _mm512_broadcastss_ps(_mm_load_ss(ap));
                __m512 bvec  = _mm512_load_ps(bp);
                cvec = _mm512_fmadd_ps(avec, bvec, cvec);
                ++ap;
                bp += b.cols;
            }
            _mm512_store_ps(&c(i,j), cvec);
        }
    }
}

// 512-bit vectorized version with ILP=4
inline void mult512_ILP4(Matrix<float> const& c,
                         Matrix<float> const& a,
                         Matrix<float> const& b) {
    if (a.cols != b.rows) {
        println("Error, dimension don't match");
        return;
    }
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < b.cols; j += 64) {
            __m512 c0 = _mm512_setzero_ps();
            __m512 c1 = _mm512_setzero_ps();
            __m512 c2 = _mm512_setzero_ps();
            __m512 c3 = _mm512_setzero_ps();

            const float* ap = &a(i,0);
            const float* const aend = ap + a.cols;
            const float* b0 = &b(0, j + 0);
            const float* b1 = &b(0, j + 16);
            const float* b2 = &b(0, j + 32);
            const float* b3 = &b(0, j + 48);

            while (ap < aend) {
                __m512 avec = _mm512_broadcastss_ps(_mm_load_ss(ap));
                c0 = _mm512_fmadd_ps(avec, _mm512_load_ps(b0), c0);
                c1 = _mm512_fmadd_ps(avec, _mm512_load_ps(b1), c1);
                c2 = _mm512_fmadd_ps(avec, _mm512_load_ps(b2), c2);
                c3 = _mm512_fmadd_ps(avec, _mm512_load_ps(b3), c3);
                ++ap;
                b0 += b.cols;
                b1 += b.cols;
                b2 += b.cols;
                b3 += b.cols;
            }

            _mm512_store_ps(&c(i, j +  0), c0);
            _mm512_store_ps(&c(i, j + 16), c1);
            _mm512_store_ps(&c(i, j + 32), c2);
            _mm512_store_ps(&c(i, j + 48), c3);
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
    // Try different multiply routines here to compare timings
    //mult(C, A, B);          // baseline
    //mult2Cols(C, A, B);    // ILP=2 version
    //mult4Cols(C, A, B);    // ILP=4 version
    //mult8Cols(C, A, B);    // ILP=8 version
    //mult16Cols(C, A, B);   // ILP=16 version
    //mult512(C, A, B);      // 512-bit intrinsics version
    mult512_ILP4(C, A, B);   // 512-bit intrinsics with ILP=4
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
