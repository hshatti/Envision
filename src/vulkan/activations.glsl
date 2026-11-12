#define acLINEAR                    0
#define acLOGISTIC                  1
#define acRELU                      2
#define acRELU6                     3
#define acRELIE                     4
#define acRAMP                      5
#define acTANH                      6
#define acPLSE                      7
#define acREVLEAKY                  8
#define acLEAKY                     9
#define acELU                       10
#define acLOGGY                     11
#define acSTAIR                     12
#define acHARDTAN                   13
#define acLHTAN                     14
#define acSELU                      15
#define acSOFTMAX                   16
#define acGELU                      17
#define acSWISH                     18
#define acMISH                      19
#define acHARD_MISH                 20
#define acNORM_CHAN                 21
#define acNORM_CHAN_SOFTMAX         22
#define acNORM_CHAN_SOFTMAX_MAXVAL  23  

layout (local_size_x = LOCAL_THREADS) in;

#include "conversion.glsl"

/*func */
nfloat stair_activate(const nfloat x)
{
  nfloat n = from_float(floor(to_float(x)));
  if (int(n) % 2 == 0) return from_float(floor(x/nfloat(2.0)));
  return from_float((x - n) + floor(x/2.0));
}

/*func */
nfloat hardtan_activate(const nfloat x)
{
    if (x < nfloat(-1)) return nfloat(-1);
    if (x > nfloat(1)) return nfloat(1);
    return (x);
}

/*func */
nfloat linear_activate(const nfloat x)
{
  return x;
}

/*func */
nfloat logistic_activate(const nfloat x)
{
  //result := 1/(1 + exp(EnsureRange(-x, minSingleExp, maxSingleExp)))
  return nfloat(1.0/(1.0 + exp(-to_float(x))));
}

/*func */
nfloat loggy_activate(const nfloat x)
{
  //result := 2/(1 + exp(EnsureRange(-x, minSingleExp, maxSingleExp))) - 1;
  return from_float(2.0/(1.0 + exp(-to_float(x))) - nfloat(1));
}

/*func */
nfloat relu_activate(const nfloat x)
{
  //return x*int(x>0);
  if (x<nfloat(0)) return nfloat(0);
  return x;
}

/*func */
nfloat relu6_activate(const nfloat x)
{
  //min_val_cmp(max_val_cmp(x, 0), 6)
  //result := EnsureRange(x,0,6);
  return  x*nfloat(x>0.0) * nfloat(x<=6.0);
}

/*func */
nfloat elu_activate(const nfloat x)
{
  return nfloat(x >= 0.0)*x + nfloat(x < 0.0)*from_float(exp(to_float(x)) - nfloat(1));
}

/*func */
nfloat selu_activate(const nfloat x)
{
  return nfloat(nfloat(x >= 0.0)*1.0507*x + nfloat(x < 0.0)*1.0507*1.6732*(exp(to_float(x))-nfloat(1)));
}

/*func */
nfloat gelu_activate(const nfloat x)
{
  return from_float(0.5*x*(1 + tanh(0.797885*x + 0.035677*pow(to_float(x), 3))));
}

/*func */
nfloat relie_activate(const nfloat x)
{
  if (x>0.0) return x;
  else return from_float(0.01*x);
}

/*func */
nfloat ramp_activate(const nfloat x)
{
  return  from_float(x*nfloat(x>0.0)+0.1*x);
}

/*func */
nfloat leaky_activate(const nfloat x)
{
  if (x>0.0) return  x;
  else return from_float(0.1*x);
}

/*func */
nfloat tanh_activate(const nfloat x)
{
  //const nfloat px = exp(x);
  //const nfloat nx = exp(-x);
  //return (px - nx)/(px + nx);
  //return 2 / (1 + exp(ensureRange(-2 * x, minSingleExp, maxSingleExp))) - 1
  return from_float(2.0/ (1.0+exp(-2.0*x)) - 1.0) ;
//  return  (exp(2*x)-1)/(exp(2*x)+1);
}

/*func */
nfloat softplus_activate(const nfloat x, const nfloat threshold)
{
    if (x > threshold)
      return (x);                // too large
    else if (x < -threshold)
      return from_float(exp(to_float(x)));    // too small
    //return (log(exp(x) + 1));
    return from_float(log(exp(to_float(x)) + 1.0));
}

/*func */
nfloat plse_activate(const nfloat x)
{
    if (x < -4.0 ) return from_float( 0.01 * (x + 4.0));
    if (x > 4.0 ) return from_float( 0.01 * (x - 4.0) + 1);
    return from_float(0.125*x + 0.5);
}

/*func */
nfloat lhtan_activate(const nfloat x)
{
    if(x < 0.0) return from_float(0.001*x);
    if(x > 1.0) return from_float(0.001*(x-1.0) + 1.0);
    return  x;
}

/*func */
nfloat silu_activate(const nfloat x)
{
    return x * logistic_activate(x) ;
}

#define  MISH_THRESHOLD from_float(20.0)
/*func */
nfloat mish_activate(const nfloat x)
{
    return x*tanh_activate(softplus_activate(x, MISH_THRESHOLD));
}
//void softmax_activate(const N:SizeInt; const x: PSingle);
//{
//  int i;
//  nfloat mx := TSingleTensor.maxv(N, Pointer(x), 1);//MaxValue(x, N);
//  for i:=0 to N-1 do
//    //x[i] := Exp(EnsureRange(x[i]-mx, minSingleExp, maxSingleExp));
//    x[i] := Exp(x[i]-mx);
//
//  mx := TSingleTensor.Sumv(N, pointer(x), 1);
//  //r:=copy(x);
//  //r.Exp();
//  for i :=0 to N-1 do
//    x[i] := x[i] / mx
//}

