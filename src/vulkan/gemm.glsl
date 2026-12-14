
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout (push_constant) uniform Params{ 
  uint M; uint N; uint K;
  float ALPHA; 
  int aOffset; uint lda; 
  int bOffset; uint ldb; 
  float BETA;
  int cOffset; uint ldc;
};

layout (binding = 0) readonly  buffer ABuffer { nfloat A[]; };
layout (binding = 1) readonly  buffer BBuffer { nfloat B[]; };
layout (binding = 2)           buffer CBuffer { nfloat C[]; };

