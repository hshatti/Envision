
#ifndef QUANT_SIZE
  #define QUANT_SIZE sizeof(nfloat)
//  const  int QUANT_SIZE = sizeof(nfloat);
#endif


#ifdef QUANTIZE_OPS
  #if QUANT_SIZE==32

  float to_float(const nfloat x){
    return float(x);
  }

  nfloat from_float(const float x){
    return nfloat(x);
  }

  #else

  float16_t to_float(const nfloat x){
    return float16_t(x);
  }

  nfloat from_float(const float x){
    return nfloat(x);
  }

  nfloat from_float(const float16_t x){
    return nfloat(x);
  }
  #endif
#else
  #define to_float nfloat
  #define from_float nfloat
#endif
