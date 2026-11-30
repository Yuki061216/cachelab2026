#include "cachelab.h"

// ============================================================
// Case 0: 2 x 2 x 2 (全寄存器加载计算)
// ============================================================
#define m case0_m
#define n case0_n
#define p case0_p

void gemm_case0(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  reg a00 = A[0], a01 = A[1], a10 = A[2], a11 = A[3];
  reg b00 = B[0], b01 = B[1], b10 = B[2], b11 = B[3];
  C[0] = a00 * b00 + a01 * b10;
  C[1] = a00 * b01 + a01 * b11;
  C[2] = a10 * b00 + a11 * b10;
  C[3] = a10 * b01 + a11 * b11;
}

#undef m
#undef n
#undef p

// ============================================================
// Case 1: 16 x 16 x 16 (6x4 极限寄存器分块 + 底部 4x4 收尾)
// ============================================================
#define m case1_m
#define n case1_n
#define p case1_p

void gemm_case1(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  // 前 12 行：6x4 寄存器分块（共 2 轮，峰值占用 36 个寄存器）
  for (reg ii = 0; ii < 12; ii += 6)
  {
    for (reg jj = 0; jj < p; jj += 4)
    {
      reg c00 = 0, c01 = 0, c02 = 0, c03 = 0;
      reg c10 = 0, c11 = 0, c12 = 0, c13 = 0;
      reg c20 = 0, c21 = 0, c22 = 0, c23 = 0;
      reg c30 = 0, c31 = 0, c32 = 0, c33 = 0;
      reg c40 = 0, c41 = 0, c42 = 0, c43 = 0;
      reg c50 = 0, c51 = 0, c52 = 0, c53 = 0;

      for (reg k = 0; k < n; ++k)
      {
        reg b0 = B[k * p + jj];
        reg b1 = B[k * p + jj + 1];
        reg b2 = B[k * p + jj + 2];
        reg b3 = B[k * p + jj + 3];

        reg a = A[ii * n + k];
        c00 += a * b0; c01 += a * b1; c02 += a * b2; c03 += a * b3;

        a = A[(ii + 1) * n + k];
        c10 += a * b0; c11 += a * b1; c12 += a * b2; c13 += a * b3;

        a = A[(ii + 2) * n + k];
        c20 += a * b0; c21 += a * b1; c22 += a * b2; c23 += a * b3;

        a = A[(ii + 3) * n + k];
        c30 += a * b0; c31 += a * b1; c32 += a * b2; c33 += a * b3;

        a = A[(ii + 4) * n + k];
        c40 += a * b0; c41 += a * b1; c42 += a * b2; c43 += a * b3;

        a = A[(ii + 5) * n + k];
        c50 += a * b0; c51 += a * b1; c52 += a * b2; c53 += a * b3;
      }

      C[ii * p + jj] = c00; C[ii * p + jj + 1] = c01; C[ii * p + jj + 2] = c02; C[ii * p + jj + 3] = c03;
      C[(ii + 1) * p + jj] = c10; C[(ii + 1) * p + jj + 1] = c11; C[(ii + 1) * p + jj + 2] = c12; C[(ii + 1) * p + jj + 3] = c13;
      C[(ii + 2) * p + jj] = c20; C[(ii + 2) * p + jj + 1] = c21; C[(ii + 2) * p + jj + 2] = c22; C[(ii + 2) * p + jj + 3] = c23;
      C[(ii + 3) * p + jj] = c30; C[(ii + 3) * p + jj + 1] = c31; C[(ii + 3) * p + jj + 2] = c32; C[(ii + 3) * p + jj + 3] = c33;
      C[(ii + 4) * p + jj] = c40; C[(ii + 4) * p + jj + 1] = c41; C[(ii + 4) * p + jj + 2] = c42; C[(ii + 4) * p + jj + 3] = c43;
      C[(ii + 5) * p + jj] = c50; C[(ii + 5) * p + jj + 1] = c51; C[(ii + 5) * p + jj + 2] = c52; C[(ii + 5) * p + jj + 3] = c53;
    }
  }

  // 底部剩余 4 行：4x4 寄存器分块
  for (reg jj = 0; jj < p; jj += 4)
  {
    reg c00 = 0, c01 = 0, c02 = 0, c03 = 0;
    reg c10 = 0, c11 = 0, c12 = 0, c13 = 0;
    reg c20 = 0, c21 = 0, c22 = 0, c23 = 0;
    reg c30 = 0, c31 = 0, c32 = 0, c33 = 0;

    for (reg k = 0; k < n; ++k)
    {
      reg b0 = B[k * p + jj];
      reg b1 = B[k * p + jj + 1];
      reg b2 = B[k * p + jj + 2];
      reg b3 = B[k * p + jj + 3];

      reg a = A[12 * n + k];
      c00 += a * b0; c01 += a * b1; c02 += a * b2; c03 += a * b3;

      a = A[13 * n + k];
      c10 += a * b0; c11 += a * b1; c12 += a * b2; c13 += a * b3;

      a = A[14 * n + k];
      c20 += a * b0; c21 += a * b1; c22 += a * b2; c23 += a * b3;

      a = A[15 * n + k];
      c30 += a * b0; c31 += a * b1; c32 += a * b2; c33 += a * b3;
    }

    C[12 * p + jj] = c00; C[12 * p + jj + 1] = c01; C[12 * p + jj + 2] = c02; C[12 * p + jj + 3] = c03;
    C[13 * p + jj] = c10; C[13 * p + jj + 1] = c11; C[13 * p + jj + 2] = c12; C[13 * p + jj + 3] = c13;
    C[14 * p + jj] = c20; C[14 * p + jj + 1] = c21; C[14 * p + jj + 2] = c22; C[14 * p + jj + 3] = c23;
    C[15 * p + jj] = c30; C[15 * p + jj + 1] = c31; C[15 * p + jj + 2] = c32; C[15 * p + jj + 3] = c33;
  }
}

#undef m
#undef n
#undef p

// ============================================================
// Case 2: 32 x 32 x 32 (4x4 寄存器分块，规避直接相联 4 行跨步冲突)
// ============================================================
#define m case2_m
#define n case2_n
#define p case2_p

void gemm_case2(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  for (reg ii = 0; ii < m; ii += 4)
  {
    for (reg jj = 0; jj < p; jj += 4)
    {
      reg c00 = 0, c01 = 0, c02 = 0, c03 = 0;
      reg c10 = 0, c11 = 0, c12 = 0, c13 = 0;
      reg c20 = 0, c21 = 0, c22 = 0, c23 = 0;
      reg c30 = 0, c31 = 0, c32 = 0, c33 = 0;

      for (reg k = 0; k < n; ++k)
      {
        reg b0 = B[k * p + jj];
        reg b1 = B[k * p + jj + 1];
        reg b2 = B[k * p + jj + 2];
        reg b3 = B[k * p + jj + 3];

        reg a = A[ii * n + k];
        c00 += a * b0; c01 += a * b1; c02 += a * b2; c03 += a * b3;

        a = A[(ii + 1) * n + k];
        c10 += a * b0; c11 += a * b1; c12 += a * b2; c13 += a * b3;

        a = A[(ii + 2) * n + k];
        c20 += a * b0; c21 += a * b1; c22 += a * b2; c23 += a * b3;

        a = A[(ii + 3) * n + k];
        c30 += a * b0; c31 += a * b1; c32 += a * b2; c33 += a * b3;
      }

      C[ii * p + jj] = c00; C[ii * p + jj + 1] = c01; C[ii * p + jj + 2] = c02; C[ii * p + jj + 3] = c03;
      C[(ii + 1) * p + jj] = c10; C[(ii + 1) * p + jj + 1] = c11; C[(ii + 1) * p + jj + 2] = c12; C[(ii + 1) * p + jj + 3] = c13;
      C[(ii + 2) * p + jj] = c20; C[(ii + 2) * p + jj + 1] = c21; C[(ii + 2) * p + jj + 2] = c22; C[(ii + 2) * p + jj + 3] = c23;
      C[(ii + 3) * p + jj] = c30; C[(ii + 3) * p + jj + 1] = c31; C[(ii + 3) * p + jj + 2] = c32; C[(ii + 3) * p + jj + 3] = c33;
    }
  }
}

#undef m
#undef n
#undef p

// ============================================================
// Case 3: 27 x 41 x 27 (6x4 主干 + 6x3/3x4/3x3 边界微内核)
// ============================================================
#define m case3_m
#define n case3_n
#define p case3_p

void gemm_case3(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  // 前 24 行：6x4 主干 + 6x3 右侧余数（共 4 轮）
  for (reg ii = 0; ii < 24; ii += 6)
  {
    for (reg jj = 0; jj < 24; jj += 4)
    {
      reg c00 = 0, c01 = 0, c02 = 0, c03 = 0;
      reg c10 = 0, c11 = 0, c12 = 0, c13 = 0;
      reg c20 = 0, c21 = 0, c22 = 0, c23 = 0;
      reg c30 = 0, c31 = 0, c32 = 0, c33 = 0;
      reg c40 = 0, c41 = 0, c42 = 0, c43 = 0;
      reg c50 = 0, c51 = 0, c52 = 0, c53 = 0;

      for (reg k = 0; k < n; ++k)
      {
        reg b0 = B[k * p + jj];
        reg b1 = B[k * p + jj + 1];
        reg b2 = B[k * p + jj + 2];
        reg b3 = B[k * p + jj + 3];

        reg a = A[ii * n + k];
        c00 += a * b0; c01 += a * b1; c02 += a * b2; c03 += a * b3;

        a = A[(ii + 1) * n + k];
        c10 += a * b0; c11 += a * b1; c12 += a * b2; c13 += a * b3;

        a = A[(ii + 2) * n + k];
        c20 += a * b0; c21 += a * b1; c22 += a * b2; c23 += a * b3;

        a = A[(ii + 3) * n + k];
        c30 += a * b0; c31 += a * b1; c32 += a * b2; c33 += a * b3;

        a = A[(ii + 4) * n + k];
        c40 += a * b0; c41 += a * b1; c42 += a * b2; c43 += a * b3;

        a = A[(ii + 5) * n + k];
        c50 += a * b0; c51 += a * b1; c52 += a * b2; c53 += a * b3;
      }

      C[ii * p + jj] = c00; C[ii * p + jj + 1] = c01; C[ii * p + jj + 2] = c02; C[ii * p + jj + 3] = c03;
      C[(ii + 1) * p + jj] = c10; C[(ii + 1) * p + jj + 1] = c11; C[(ii + 1) * p + jj + 2] = c12; C[(ii + 1) * p + jj + 3] = c13;
      C[(ii + 2) * p + jj] = c20; C[(ii + 2) * p + jj + 1] = c21; C[(ii + 2) * p + jj + 2] = c22; C[(ii + 2) * p + jj + 3] = c23;
      C[(ii + 3) * p + jj] = c30; C[(ii + 3) * p + jj + 1] = c31; C[(ii + 3) * p + jj + 2] = c32; C[(ii + 3) * p + jj + 3] = c33;
      C[(ii + 4) * p + jj] = c40; C[(ii + 4) * p + jj + 1] = c41; C[(ii + 4) * p + jj + 2] = c42; C[(ii + 4) * p + jj + 3] = c43;
      C[(ii + 5) * p + jj] = c50; C[(ii + 5) * p + jj + 1] = c51; C[(ii + 5) * p + jj + 2] = c52; C[(ii + 5) * p + jj + 3] = c53;
    }

    // 右侧余数 3 列：6x3 寄存器分块
    {
      reg c00 = 0, c01 = 0, c02 = 0;
      reg c10 = 0, c11 = 0, c12 = 0;
      reg c20 = 0, c21 = 0, c22 = 0;
      reg c30 = 0, c31 = 0, c32 = 0;
      reg c40 = 0, c41 = 0, c42 = 0;
      reg c50 = 0, c51 = 0, c52 = 0;

      for (reg k = 0; k < n; ++k)
      {
        reg b0 = B[k * p + 24];
        reg b1 = B[k * p + 25];
        reg b2 = B[k * p + 26];

        reg a = A[ii * n + k];
        c00 += a * b0; c01 += a * b1; c02 += a * b2;

        a = A[(ii + 1) * n + k];
        c10 += a * b0; c11 += a * b1; c12 += a * b2;

        a = A[(ii + 2) * n + k];
        c20 += a * b0; c21 += a * b1; c22 += a * b2;

        a = A[(ii + 3) * n + k];
        c30 += a * b0; c31 += a * b1; c32 += a * b2;

        a = A[(ii + 4) * n + k];
        c40 += a * b0; c41 += a * b1; c42 += a * b2;

        a = A[(ii + 5) * n + k];
        c50 += a * b0; c51 += a * b1; c52 += a * b2;
      }

      C[ii * p + 24] = c00; C[ii * p + 25] = c01; C[ii * p + 26] = c02;
      C[(ii + 1) * p + 24] = c10; C[(ii + 1) * p + 25] = c11; C[(ii + 1) * p + 26] = c12;
      C[(ii + 2) * p + 24] = c20; C[(ii + 2) * p + 25] = c21; C[(ii + 2) * p + 26] = c22;
      C[(ii + 3) * p + 24] = c30; C[(ii + 3) * p + 25] = c31; C[(ii + 3) * p + 26] = c32;
      C[(ii + 4) * p + 24] = c40; C[(ii + 4) * p + 25] = c41; C[(ii + 4) * p + 26] = c42;
      C[(ii + 5) * p + 24] = c50; C[(ii + 5) * p + 25] = c51; C[(ii + 5) * p + 26] = c52;
    }
  }

  // 底部余数 3 行：3x4 寄存器分块
  for (reg jj = 0; jj < 24; jj += 4)
  {
    reg c00 = 0, c01 = 0, c02 = 0, c03 = 0;
    reg c10 = 0, c11 = 0, c12 = 0, c13 = 0;
    reg c20 = 0, c21 = 0, c22 = 0, c23 = 0;

    for (reg k = 0; k < n; ++k)
    {
      reg b0 = B[k * p + jj];
      reg b1 = B[k * p + jj + 1];
      reg b2 = B[k * p + jj + 2];
      reg b3 = B[k * p + jj + 3];

      reg a = A[24 * n + k];
      c00 += a * b0; c01 += a * b1; c02 += a * b2; c03 += a * b3;

      a = A[25 * n + k];
      c10 += a * b0; c11 += a * b1; c12 += a * b2; c13 += a * b3;

      a = A[26 * n + k];
      c20 += a * b0; c21 += a * b1; c22 += a * b2; c23 += a * b3;
    }

    C[24 * p + jj] = c00; C[24 * p + jj + 1] = c01; C[24 * p + jj + 2] = c02; C[24 * p + jj + 3] = c03;
    C[25 * p + jj] = c10; C[25 * p + jj + 1] = c11; C[25 * p + jj + 2] = c12; C[25 * p + jj + 3] = c13;
    C[26 * p + jj] = c20; C[26 * p + jj + 1] = c21; C[26 * p + jj + 2] = c22; C[26 * p + jj + 3] = c23;
  }

  // 右下角 3x3
  {
    reg c00 = 0, c01 = 0, c02 = 0;
    reg c10 = 0, c11 = 0, c12 = 0;
    reg c20 = 0, c21 = 0, c22 = 0;

    for (reg k = 0; k < n; ++k)
    {
      reg b0 = B[k * p + 24];
      reg b1 = B[k * p + 25];
      reg b2 = B[k * p + 26];

      reg a = A[24 * n + k];
      c00 += a * b0; c01 += a * b1; c02 += a * b2;

      a = A[25 * n + k];
      c10 += a * b0; c11 += a * b1; c12 += a * b2;

      a = A[26 * n + k];
      c20 += a * b0; c21 += a * b1; c22 += a * b2;
    }

    C[24 * p + 24] = c00; C[24 * p + 25] = c01; C[24 * p + 26] = c02;
    C[25 * p + 24] = c10; C[25 * p + 25] = c11; C[25 * p + 26] = c12;
    C[26 * p + 24] = c20; C[26 * p + 25] = c21; C[26 * p + 26] = c22;
  }
}

#undef m
#undef n
#undef p