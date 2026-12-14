unit quicknncpu;

{$ifdef FPC}
  //{$ifdef USE_CPP_GEMM}
    //{$linklib msvcrt.dll}
    //{$linklib gomp.dll.a}
  //{$endif}
  {$PackRecords C}
  {$mode Delphi}
  {$modeswitch advancedrecords}
  {$modeswitch typehelpers}
  {$modeswitch nestedprocvars}
  {$ifdef CPUX64}
    {$asmmode intel}
    {$FPUType AVX2}
  {$endif}
  {$if defined(darwin)}
    {$LinkFramework accelerate}
  {$endif}
{$endif}

{$ifdef CPUX64}
//{$EXCESSPRECISION OFF}
{$endif}
{$C+} // enable assertions
{$H+} // longstrings
{$M+} // include typeinfo
{$pointermath on} // manipulate, inc, dec, cast pointers
{$T+} // typed pointer when @ is used
{$R+} // raise an error when trying to access arrays out of their bounds
{$Z4} // aligh enums to 4 bytes (compatibility with external routines)

//{$define USE_MULTITHREADING}

interface
uses
  SysUtils, classes, Math, typinfo
  {$if defined(MSWINDOWS)}
  , windows
  {$elseif defined(DARWIN)}
  {$elseif defined(UNIX)}
  , dynlibs
  //, unixbase
  {$endif}
  {$ifdef USE_MULTITHREADING}
  , steroids
  {$endif}
  , quicknn_common
  //, sixel
  ;

//{$if not declared(CBLAS_LAYOUT)}
//type
//  CBLAS_Layout = (CblasRowMajor = 101, CblasColMajor = 102);
//{$else}
//const
//  CblasRowMajor = CBLAS_Layout.CblasRowMajor;
//  CblasColMajor = CBLAS_Layout.CblasColMajor;
//{$endif}

//{$if not declared(CBLAS_ORDER)}
//type
//  CBLAS_ORDER = CBLAS_Layout;
//{$endif}
//{$if not declared(CBLAS_TRANSPOSE)}
//type
//  CBLAS_TRANSPOSE = (CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans =
//    113, CblasConjNoTrans = 114);
//{$else}
//const
  //CblasNoTrans = CBLAS_TRANSPOSE.CblasNoTrans;
  //CblasTrans = CBLAS_TRANSPOSE.CblasTrans;
  //CblasConjTrans = CBLAS_TRANSPOSE.CblasConjTrans;
  //CblasConjNoTrans = CBLAS_TRANSPOSE.CblasConjNoTrans ;
//{$endif}


(* Global callback pointers - set by caller before inference *)
// Add and Mul terms used for vector vector element wise operations
// Scale and Bias terms used for vector Scalar element wise operations
type

  CBLAS_Layout = quicknn_common.CBLAS_Layout;
  CBLAS_ORDER = quicknn_common.CBLAS_Layout;
  CBLAS_TRANSPOSE = quicknn_common.CBLAS_TRANSPOSE;


{ TQNNSingleOPS }

  TQNNSingleOPS = class
  private
    class function cubicInterpolation(const a, b, c, d, t: Single): Single;overload;static;
    class function cubicInterpolation(const b, c, t: Single): Single;overload;static;
    class function linearInterpolation(const a, b, t: Single): Single;static;
    class function qasum(n: int64; x: PSingle; incx: int64): Single; winapi; static;
    class procedure qaxpy(n: int64; alpha: single; x: PSingle; y: PSingle);static;
    class procedure qaxpyStrided(n: int64; alpha: single; x: PSingle; incx: int64; y: PSingle; incy: int64); winapi;static;
    class function qdot(N: int64; x: PSingle; y: PSingle): single;static;
    class function qdotStrided(n: int64; x: PSingle; incx: int64; y: PSingle; incy: int64): single; winapi;static;
    class procedure qgemm(Order: CBLAS_ORDER; TransA: CBLAS_TRANSPOSE;
      TransB: CBLAS_TRANSPOSE; M: int64; N: int64; K: int64; alpha: single;
      A: PSingle; lda: int64; B: PSingle; ldb: int64; beta: single;
      C: PSingle; ldc: int64); WINAPI; static;
    class procedure qscale(N: int64; alpha: single; X: PSingle; incX: int64); WINAPI;static;
  public
  class var
    cblas_sgemm : procedure (Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
                alpha:single; A:PSingle; lda:int64; B:PSingle; ldb:int64; beta:single; C:PSingle; ldc:int64); winapi ;
    cblas_saxpy : procedure (n:int64; alpha:single; x:PSingle; incx:int64; y:PSingle; incy:int64); winapi ;
    cblas_sdot : function (n:int64; x:PSingle; incx:int64; y:PSingle; incy:int64):single; winapi ;
    cblas_sasum : function (n:int64; x:PSingle; incx:int64):Single; winapi ;
    cblas_sscal : procedure (N:int64; alpha:Single; X:PSingle; incX:int64 = 1); winapi ;
    cblas_sbgemm : procedure(Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
                 alpha:single; A:PBF16; lda:int64; B:PBF16; ldb:int64; beta:single; C:PSingle; ldc:int64); winapi ;
    openblas_set_num_threads : procedure (num_threads:longint); winapi;
    openblas_get_num_threads : function ():longint; winapi;
    openblas_get_num_procs : function ():longint; winapi;
    openblas_get_config : function ():PAnsiChar;
    openblas_get_corename : function ():PAnsiChar;

    isUsingBlas : boolean;
    workspace : TArray<Single>;
  public
    class procedure cblas_gemm(Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
                 alpha:single; A:PSingle; lda:int64; B:PSingle; ldb:int64; beta:single; C:PSingle; ldc:int64);
    class procedure cblas_axpy(n:int64; alpha:single; x:PSingle; incx:int64; y:PSingle; incy:int64);
    class procedure cblas_scal(N:int64; alpha:Single; X:PSingle; incX:int64 = 1);
    class function cblas_dot(n:int64; x:PSingle; incx:int64; y:PSingle; incy:int64):single;
    class function cblas_asum(n:int64; x:PSingle; incx:int64):Single;

    class procedure printCompare(const N: longint; const src1, src2: PSingle; const isSumSqrDiff: boolean=false);

    class procedure printStat(const src: PSingle; const N: longint);
    class procedure QNNAdd(const dst, a, b: PSingle; const N:integer);   overload;
    class procedure QNNAddInplace(const dst, a: PSingle; const N:integer);   overload;
    class procedure QNNMul(const dst, a, b: PSingle; const N:integer);   overload;
    class procedure QNNMulInplace(const dst, a: PSingle; const N:integer);   overload;
    class procedure QNNScale(const dst, src:PSingle; const aScale:Single; const N:longint);   overload;
    class procedure QNNScaleInplace(const dst: PSingle; const aScale: Single; const N: longint);overload;
    class procedure QNNBias(const dst, src:PSingle; const aBias:Single; const N:longint);overload;
    class procedure QNNBiasInplace(const dst:PSingle; const aBias:Single; const N:longint);overload;


    class procedure QNNFusedMulAdd(const dst, src, srcM, srcA:PSingle; const N:longint);overload;
    class procedure QNNFusedAddMul(const dst, src, srcA, srcM:PSingle; const N:longint);overload;
    class procedure QNNFusedScaleBias(const dst, src:PSingle; const aScale, aBias:Single; const N:longint);overload;
    class procedure QNNFusedBiasScale(const dst, src:PSingle; const aBias, aScale:Single; const N:longint);overload;
    class procedure QNNFusedMulScale(const dst, src1, src2:PSingle; const aScale:Single; const N:longint);overload;
    class procedure QNNFusedBiasMulScale(const dst, src, srcM:PSingle; const aBias, aScale:Single; const N:longint);overload;
    class procedure QNNFusedScaleAdd(const dst, src, srcAdd:PSingle; const aScale:Single; const N:longint); overload;
    class procedure QNNFusedBiasAdd(const dst, src, srcA:PSingle; const aBias:Single; const N:longint); overload;
    class function QNNDot(const a, b:PSingle; const N:longint):Single;

    class procedure QNNAccAdd(const dst, a, b: PSingle; const N:integer);   overload;
    class procedure QNNAccMul(const dst, a, b: PSingle; const N:integer);   overload;

    class procedure QNNMatMulNN(const C, A, B: TMemoryBlock; const M, K, N:integer);   overload;
    class procedure QNNMatMulNT(const C, A, B: TMemoryBlock; const M, K, N:integer);   overload;
    class procedure QNNMatMulTN(const C, A, B: TMemoryBlock; const M, K, N:integer);   overload;

    class procedure QNNMatTranspose(const dst, src: PSingle; const srcRows, srcCols: longint; srcStride:longint=0; dstStride:longint=0);
    class procedure QNNLinear(const dst, x, W, B:PSingle; const seqLen, inDIM, outDIM: integer);
    class procedure QNNLinearNoBias(const dst, x, W:PSingle; const seqLen, inDIM, outDIM: integer);
    class procedure QNNLinearNoBias_BF16(const dst, x:PSingle; const W: PBF16; const seqLen, inDIM, outDIM: integer);
    class procedure QNNIm2Col(const aChannels, aHeight, aWidth
                           , kernelHeight, kernelWidth
                           , padHeight, padWidth
                           , strideY, strideX
                           , dilationY, dilationX: integer
                           ; const im: PSingle; const col: PSingle
                           ; const imOffset: integer =0 ; const colOffset: integer =0
                           ; const MultiThread: boolean = False);

    class procedure QNNIm2ColStridedBatched(const aChannels, aHeight, aWidth
                           , kernelHeight, kernelWidth, padHeight, padWidth
                           , strideY, strideX, dilationY, dilationX: integer
                           ; const im: PSingle; const imStride, imOffset: integer
                           ; const col: PSingle; const colStride, colOffset: integer
                           ; const batch:integer);

    class procedure QNNConv2d( const dst, src, weights, bias:PSingle;
                          const in_ch, out_ch, H, W, kH, kW, stride, padding:longint; const batch:longint =1);

    class procedure QNNNorm(const N:longint; const dst, src:PSingle; const weights:PSingle = nil ; const stride:longint = 1; const isPopulation:boolean = true);      overload;
    class procedure QNNNormRows(const dst, src, weights:PSingle; const rows, dim: integer; const isPopulation:boolean = true);      overload;
    class procedure QNNMeansVars(const src, means, vars:PSingle; const rows, dim: integer; const batch: integer = 1; const isPopulation:boolean = true);      overload;
    class procedure QNNRMSNorm(const N:longint; const dst, src:PSingle; const weights:PSingle = nil; const stride:longint = 1);   overload;
    class procedure QNNRMSNormRows(const dst, src, weights:PSingle; const rows, dim: integer); overload;
    class procedure QNNTanh(const dst, src:PSingle; const N:longint);
    class procedure QNNTanhInplace(const dst:PSingle; const N:longint);

    class procedure QNNQKRMSNorm(const Q, K, QWeights, KWeights:PSingle; const seq, heads, headDim:longint); overload;
    class procedure QNNRMSNormSeq(const dst, normWeights:PSingle; const seq, heads, headDim:longint); overload;

    class procedure QNNGroupNorm(const dst, src, gamma, beta : PSingle; const batch, channels, H, W, num_groups:integer);
    class procedure QNNBatchNorm(const dst, src, running_mean, running_var, gamma, beta : PSingle; const batch, channels, H, W: integer);

    class procedure QNNMinMax(const N:integer; const src:PSingle; out outMin, outMax: Single; const argMin: PInteger; const argMax:PInteger = nil; const stride:integer=1);
    class function QNNMax(const N:integer; const src:PSingle; const arg:PInteger = nil; const stride:integer=1):Single;
    class function QNNMin(const N:integer; const src:PSingle; const arg:PInteger = nil; const stride:integer=1):Single;
    class function QNNMaxAbs(const N:integer; const src:PSingle; const stride:integer=1):Single;
    class function QNNMinAbs(const N:integer; const src:PSingle; const stride:integer=1):Single;
    class function QNNArgMax(const N:integer; const src:PSingle; const stride:integer=1):integer;
    class function QNNArgMin(const N:integer; const src:PSingle; const stride:integer=1):integer;
    class function QNNSum(const N:integer; const src:PSingle; const stride:integer=1):Single;
    class function QNNSumSqr(const N:integer; const src:PSingle; const stride:integer=1):Single;
    class function QNNSumSqrDiff(const N: integer; const src:PSingle; const aMean:Single; const stride:integer=1):Single;overload;
    class function QNNSqrDistance(const N: integer; const src1, src2:PSingle; const stride:integer=1):Single;overload;
    class function QNNMaxAbsDiff2(const N: integer; const src1, src2: PSingle; out outSrc1, outSrc2:Single; const stride: integer=1): Single; overload;
    class function QNNMaxAbsDiff(const N: integer; const src1, src2: PSingle; const stride: integer=1): Single; overload;
    class function QNNSumAbsDiff(const N: integer; const src1, src2: PSingle; const stride: integer=1): Single;  overload;
    class function QNNSumAbsDiffScalar(const N: integer; const src: PSingle; const aMean:Single; const stride: integer=1): Single;  overload;
    class function QNNMean(const N:integer; const src:PSingle; const stride:integer=1):Single;
    class function QNNVariance(const N:integer; const src:PSingle; const aMean:Single; const stride:integer=1; const isPopulation:boolean=true):Single;
    class procedure QNNSigmoidInplace(const x: PSingle; const N:integer); overload;
    class procedure QNNSigmoid(const dst, src: PSingle; const N:integer); overload;
    class procedure QNNSiluInplace(const x:PSingle; const N:integer);     overload;
    class procedure QNNSilu(const dst, src:PSingle; const N:integer);     overload;
    class procedure QNNSiluMul(const gate, up:PSingle; const N:integer);
    class procedure QNNSoftmax(const x: PSingle; const N: integer); overload;
    class procedure QNNSoftmaxRows(const x: PSingle; const rows, cols: integer); overload;
    class procedure QNNAttention(const dst, Q, K, V: PSingle; const batch, heads, seq_q, seq_k, head_dim: longint; scale: Single = 0);
    class procedure QNNFlashAttentionHead(const dst, Q, K, V: PSingle; const seq_q, seq_k, head_dim: longint; const scale: Single);
    class procedure QNNFlashAttentionHeadTiled(const dst, Q, K, V: PSingle; const seq_q, seq_k, head_dim: longint;
                          const scale: Single; const tile_scores: PSingle; const q_tile_size, k_tile_size: longint);
    class procedure QNNFlashAttention(const dst, Q, K, V: PSingle; const batch, heads, seq_q, seq_k, head_dim: longint; scale: Single = 0);
    class procedure QNNUpSampleNearest(const dst, src: PSingle; const batch, channels, H, W, scale_h, scale_w: longint);
    class procedure QNNUpSample(const dst, src: PSingle; const batch, channels, H, W:longint; const scale_h, scale_w: Single; const interpolation:TInterpolation = iNearest);
    class procedure QNNPatchify(const dst, src: PSingle; const batch, channels, H, W, patch_size: longint);
    class procedure QNNUnpatchify(const dst, src: PSingle; const batch, channels, H, W, patch_size: longint);
    class procedure QNNPermut(const dst, src:PSingle; const axisPerm:TArray<byte>; const inShape:TArray<int64>; var outShape:TArray<Int64>);
    class procedure QNNReduce(const dst, src: PSingle; const inShape, reduceAxes: TArray<int64>; const reduceCb: TReduceFunc; const divideByCount: boolean; out outShape: TArray<int64>; const keepDims: boolean = false); overload;
    class procedure QNNReduce(const dst, src: PSingle; const inShape, reduceAxes: TArray<int64>; const reduceOp: TReduceOp; const divideByCount: boolean; out outShape: TArray<int64>; const keepDims: boolean = false); overload;
    class procedure QNNReduce(const dst, src: PSingle; const inShape, reduceAxes: TArray<int64>; const reduceCbVec: TReduceVecCb; const reduceCbBin: TReduceFunc; const divideByCount: boolean; out outShape: TArray<int64>; const keepDims: boolean = false); overload;   // [NEW:QNNReduceVec]
    class procedure QNNBroadcastCombine(const dst, src, ref: PSingle; const srcShape, refShape: TArray<int64>; const cb: TReduceFunc; out outShape: TArray<int64>); overload;   // [NEW:QNNBroadcastCombine] elementwise binary-callback with numpy/torch broadcasting
    class procedure QNNBroadcastCombine(const dst, src, ref: PSingle; const srcShape, refShape: TArray<int64>; const cbVec: TCombineVecCb; out outShape: TArray<int64>); overload;    // [NEW:QNNBroadcastCombineVec] vector-callback overload
    class procedure QNNCopy(const dst, src:PSingle; const N:integer); overload;
    class procedure QNNCopy(const dst, src:PByte; const N:integer); overload;
    class procedure QNNCopyStrided(const dst:PSingle; const dstStride:integer; const src:PSingle; const srcStride: integer; const N:integer); overload;
    class procedure QNNFill(const dst:PSingle; const val:Single; const N:integer; const stride:integer=1);
    class procedure QNNlinSpace(const dst:PSingle; const start, stop:Single; const N:integer; const incEndPoint:boolean = true; const stride:integer=1);
    class procedure QNNBroadcast(const dst:PSingle; const src:PSingle; const srcSize, N:integer; const stride:integer=1);
    class procedure QNNGatedAdd(const dst, gate, proj:psingle; const seq, hidden:integer);
    //class procedure QNNComputeRoPE2(const dst:PSingle; const maxSeq, dim:longint; const theta:Single);           overload;
    class procedure QNNComputeRoPE(const cosOut,sinOut:PSingle; const maxSeqLen, headDim:longint; const theta:Single; const stride:longint = 1); overload;
    //class procedure QNNComputeRoPE2D(const cosDst,sinDst:PSingle; const patch_h, patch_w, dim:longint; const theta:Single; const offset_t :longint = 0);
    class procedure QNNComputeRoPE2D(const cosDst,sinDst:PSingle; const patch_h, patch_w, dim:longint; const theta:Single; const offset_t:longint);
    class procedure QNNComputeRoPEText(const cosDst, sinDst: PSingle; const txt_seq, axis_dim: longint; const theta: Single);
    //class procedure QNNApplyRoPE(const dst, freqs: PSingle; const batch, seq, heads, head_dim: longint);        overload;
    //class procedure QNNApplyRoPE2(const dst, cosIn, sinIn: PSingle; const numHeads, headDim: longint); overload;
    class procedure QNNApplyRoPE(const dst, cosIn, sinIn: PSingle; const seqLen, numHeads, headDim: longint; const interleaved:boolean = false); overload;
    //class procedure QNNApplyRoPEQK(const q, k, cosIn, sinIn:PSingle; const seq_len, num_q_heads, num_kv_heads, head_dim:longint); overload;

    class procedure QNNApplyRoPE2D(const dst, cos_freq, sin_freq : PSingle; const seq, heads, head_dim{, dim}: longint);
    //Positional Embedding
    class function QNNTimeStepEmbedding(const t : Single;const dim:integer; const max_period:Single):TMemoryBlock;
    class procedure QNNMatTriangularFill(const dim:integer; const dst:PSingle; const val:Single; const mask:PLongint=nil);
    class procedure QNNMaskFill(const dst: PSingle; const mask:PLongint; const val:Single; const rows, cols:longint);
     // Adaptive Layer Normalization
    class procedure QNNAdaLN(const dst, src, bias, scale:PSingle; const seq, hidden:longint; const eps:Single=EPSILON);

    class procedure QNNLINEAR_BF16_OR_F32(const dst, src:PSingle; const weight:TMemoryBlock; const weight_bf16:TMemoryBlock; const seq, srcDim, dstDim:integer);inline;
  end;

{$if defined(CPUX64) and defined(USE_AVX2)}
procedure SingleToBF16_x8_avx2(const src: PSingle; const dst:PBF16);
procedure BF16ToSingle_x8_avx2(const src: PBF16; const dst:PSingle);
{$endif}

procedure printStat(const src:TMemoryBlock);                overload;
//procedure writeTensor(const buf:TMemoryBlock);
//function readTensor():TMemoryBlock;
//function readArray():TArray<integer>;
procedure compareArray(const a, b:TArray<Integer>; const Epsilon:single=0.0);             overload;
procedure compareArray(const a, b: PInteger; const N:longint);  overload;
procedure compareArray(const a, b: PSingle; const N:longint; const Epsilon:single=0.0);  overload;
procedure printArray(const src:PSingle; const N:longint);     overload;
procedure printArray(const src:PLongint; const N:longint);    overload;
procedure printArray(const src:PInt64; const N:longint);    overload;
procedure randArray(const N:longint; const dst:PSingle; const Amin:single=-5.0; Amax:Single=5.0);  {$if defined(MACOS) or defined(DARWIN) or defined(USE_STATIC_LINK)}

procedure cblas_saxpy(n:int64; alpha:single; x:Psingle; incx:int64; y:Psingle; incy:int64); winapi ; external;
function  cblas_sdot (n:int64; x:Psingle; incx:int64; y:Psingle; incy:int64):single; winapi ; external;
function  cblas_sasum(n:int64; x:Psingle; incx:int64):single; winapi ; external;
procedure cblas_sscal(N:int64; alpha:single; X:Psingle; incX:int64); winapi ; external;
procedure cblas_sgemm(Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
                      alpha:single; A:Psingle; lda:int64; B:Psingle; ldb:int64; beta:single; C:Psingle; ldc:int64); winapi ; external;

procedure cblas_daxpy(n:int64; alpha:double; x:PDouble; incx:int64; y:PDouble; incy:int64); winapi ; external;
function  cblas_ddot (n:int64; x:PDouble; incx:int64; y:PDouble; incy:int64):double; winapi ; external;
function  cblas_dasum(n:int64; x:PDouble; incx:int64):double; winapi ; external;
procedure cblas_dscal(N:int64; alpha:double; X:PDouble; incX:int64); winapi ; external;
procedure cblas_dgemm(Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
                      alpha:double; A:PDouble; lda:int64; B:PDouble; ldb:int64; beta:double; C:PDouble; ldc:int64); winapi ; external;
{$endif}

procedure AltPermut(const dst, src : PSingle; const InShape:TArray<int64>; const AxisPerm: TArray<byte>);
procedure OP_IMPL_FAIL();inline;

var
  hBLASLib : HMODULE;

const
  DEBUG_GEMM_DIM:boolean =false;
  OP_NOT_IMPL= 'Operation is not implemented for this device/datatype!';

implementation
uses termesc;

//var vk : TQNNVulkan;

procedure OP_IMPL_FAIL();
begin
  assert(false, OP_NOT_IMPL)
end;

function sqr(const x:Single):Single;inline;
begin
  exit(x*x)
end;

//{$macro on}
//{$define fast_exp:=exp}

function fast_exp( x:single):single;inline;
var
  n, r, p:single;
  v : record
    case boolean of
      false :(i:longint);
      true  :(f:single)
  end;
const
  MAX_EXP = single( 8.872283E+001);
  MIN_EXP = single(-8.733654E+001);

begin
  //result := exp(x)
    if (x < -87.33) then  exit( 0.0);
    if (x > 88.72)  then exit( 1e38);
    //if (x < MIN_EXP) then  x := MIN_EXP;
    //if (x > MAX_EXP)  then  x := MAX_EXP;
    n := floor(x * 1.4426950408889634 + 0.5);
    r := x - n * 0.6931471805599453;
    p := 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 +
              r * (0.04166667 + r * 0.00833333))));
    v.f := p;
    inc(v.i, trunc(n) shl 23);
    result := v.f;
end;

{$i ops_avx2.inc}
{$i ops_avx512_bf16.inc}

class procedure TQNNSingleOPS.cblas_gemm(Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
                      alpha:single; A:PSingle; lda:int64; B:PSingle; ldb:int64; beta:single; C:PSingle; ldc:int64);
var

  C2, C1 :TArray<single>;
  C2_PTR, C1_PTR:PSingle ;
var y,x:longint;
begin

  if DEBUG_GEMM_DIM and IsConsole then
    writeln(#13#10, TransA:10, TransB:10, M:10, N:10, K:10);

  //setLength(C2, M*N);
  //C2_PTR := pointer(C2);
  //for y:=0 to M-1 do
  //  move(C[y*ldc], C2_PTR[y*N], N*sizeOf(single));

  cblas_sgemm(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    //qgemm(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);

  //setLength(C1, M*N);
  //C1_PTR := pointer(C1);
  //for y:=0 to M-1 do
  //  move(C[y*ldc], C1_PTR[y*N], N*sizeOf(single));
  //
  //qgemm(Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C2_PTR, N);
  //
  //writeln('');
  //writeln(ifthen(TransA=CblasTrans,'T','N'), ifthen(TransB=CblasTrans,'T','N'));
  //printCompare(M*N, C1_PTR, C2_PTR);
  //writeln('');
  //readln
end;

class procedure TQNNSingleOPS.cblas_axpy(n:int64; alpha:single; x:PSingle; incx:int64; y:PSingle; incy:int64);
begin
  cblas_saxpy(n, alpha, x, incx, y, incy)
end;

class procedure TQNNSingleOPS.cblas_scal(N:int64; alpha:Single; X:PSingle; incX:int64);
begin
  cblas_sscal(N, alpha, X, incX)
end;

class function TQNNSingleOPS.cblas_dot(n:int64; x:PSingle; incx:int64; y:PSingle; incy:int64):single;
begin
  cblas_sdot(n, x, incx, y, incy)
end;

class function TQNNSingleOPS.cblas_asum(n:int64; x:PSingle; incx:int64):Single;
begin
  cblas_sasum(n, x, incx)
end;

class procedure TQNNSingleOPS.QNNMinMax(const N: integer; const src: PSingle; out outMin,
  outMax: Single; const argMin: PInteger; const argMax: PInteger;
  const stride: integer);
var i,m:integer;
begin
  assert(assigned(src), 'ERROR QNNMax: [src] is empty!');
  outMin := src[0];
  outMax := src[0];
  if assigned(argMax) then argMax^ := 0;
  if assigned(argMin) then argMin^ := 0;
  if stride=1 then begin
    for i:=1 to N-1 do begin
      if src[i]>outMax then begin
        outMax := src[i];
        if assigned(argMax) then argMax^ :=i
      end;
      if src[i]<outMin then begin
        outMin := src[i];
        if assigned(argMin) then argMin^ :=i
      end;
    end
  end else
    for i:=1 to N-1 do begin
      if src[i*stride]<outMax then begin
        outMax := src[i*stride];
        if assigned(argMax) then argMax^ :=i*stride
      end;
      if src[i*stride]<outMin then begin
        outMin := src[i*stride];
        if assigned(argMin) then argMin^ :=i*stride
      end
    end
end;

class function TQNNSingleOPS.QNNMax(const N: integer; const src: PSingle; const arg: PInteger;
  const stride: integer): Single;
var i,m:integer;
begin
  assert(assigned(src), 'ERROR QNNMax: [src] is empty!');
  result := src[0];
  if assigned(arg) then arg^ := 0;
  if stride=1 then begin
    {$if defined(CPUX64) and defined(USE_AVX2)}
    if not assigned(arg) then exit(sMax_avx2(N, src));
    {$endif}
    for i:=1 to N-1 do
      if src[i]>result then begin
        result := src[i];
        if assigned(arg) then arg^ :=i
      end
  end else
    for i:=1 to N-1 do
      if src[i*stride]>result then begin
        result := src[i*stride];
        if assigned(arg) then arg^ :=i*stride
      end

end;

class function TQNNSingleOPS.QNNMin(const N: integer; const src: PSingle; const arg:PInteger; const stride: integer): Single;
var i,m:integer;
begin
  assert(assigned(src), 'ERROR QNNMin: [src] is empty!');
  result := src[0];
  if assigned(arg) then arg^ := 0;
  if stride=1 then begin
    {$if defined(CPUX64) and defined(USE_AVX2)}
    if not assigned(arg) then exit(sMin_avx2(N, src));
    {$endif}
    for i:=1 to N-1 do
      if src[i]<result then begin
        result := src[i];
        if assigned(arg) then arg^ := i
      end;
  end else
    for i:=1 to N-1 do
      if src[i*stride]<result then begin
        result := src[i*stride];
        if assigned(arg) then arg^ := i*stride
      end
end;

class function TQNNSingleOPS.QNNMaxAbs(const N: integer; const src: PSingle; const stride: integer): Single;
var i:integer;
  ab:Single;
begin
  assert(assigned(src), 'ERROR QNNMin: [src] is empty!');
  result := abs(src[0]);
  if stride=1 then begin
    for i:=1 to N-1 do begin
      ab := abs(src[i]);
      if ab>result then result := ab;
    end;
  end else begin
    for i:=1 to N-1 do
      ab := abs(src[i*stride]);
      if ab>result then result := ab;
  end;
end;

class function TQNNSingleOPS.QNNMinAbs(const N: integer; const src: PSingle; const stride: integer): Single;
var i:integer;
  ab:Single;
begin
  assert(assigned(src), 'ERROR QNNMin: [src] is empty!');
  result := abs(src[0]);
  if stride=1 then begin
    for i:=1 to N-1 do begin
      ab := abs(src[i]);
      if ab<result then result := ab;
    end;
  end else begin
    for i:=1 to N-1 do
      ab := abs(src[i*stride]);
      if ab<result then result := ab;
  end;
end;

class function TQNNSingleOPS.QNNArgMax(const N: integer; const src: PSingle; const stride: integer): integer;
var
  i:integer;
  ma : Single;
begin
  assert(assigned(src), 'ERROR QNNArgMax: [src] is empty!');
  ma := src[0];
  result := 0;
  if stride=1 then begin
    for i:=1 to N-1 do
      if src[i]>ma then begin ma := src[i]; result := i end;
  end else
    for i:=1 to N-1 do
      if src[i*stride]>ma then begin ma := src[i*stride]; result := i end;

end;

class function TQNNSingleOPS.QNNArgMin(const N: integer; const src: PSingle; const stride: integer): integer;
var i:integer;
    mi : Single;
begin
  assert(assigned(src), 'ERROR QNNArgMin: [src] is empty!');
  mi := src[0];
  if stride=1 then begin
    for i:=1 to N-1 do
      if src[i]<mi then begin mi := src[i]; result := i end;
  end else
    for i:=1 to N-1 do
      if src[i*stride]<mi then begin mi := src[i*stride]; result := i end;
end;

class function TQNNSingleOPS.QNNSum(const N: integer; const src: PSingle; const stride: integer): Single;
var i: integer;
begin
  result := 0;
  if stride=1 then
    {$if defined(CPUX64) and defined(USE_AVX2)}
    exit(sSum_avx2(N, src))
    {$else}
    for i:=0 to N-1 do
      result := result + src[i]
    {$endif}
  else
    for i:=0 to N-1 do
      result := result + src[i*stride];
end;

class function TQNNSingleOPS.QNNSumSqr(const N: integer; const src: PSingle; const stride: integer): Single;
var i: integer;
begin
  // todo simdify SumSqr
  result := 0;
  if stride=1 then
    {$if defined(CPUX64) and defined(USE_AVX2)}
     exit(sSumSqr_avx2(N, src))
    {$else}
    for i:=0 to N-1 do
      result := result + sqr(src[i])
    {$endif}
  else
    for i:=0 to N-1 do
      result := result + sqr(src[i*stride]);
end;

class function TQNNSingleOPS.QNNSumSqrDiff(const N: integer; const src: PSingle; const aMean: Single; const stride: integer): Single;
var i: integer;
begin
  // todo simdify mean
  result := 0;
  if stride=1 then
    {$if defined(CPUX64) and defined(USE_AVX2)}
    exit(sSumSqrDiff_avx2(N, src, @amean))
    {$else}
    for i:=0 to N-1 do
      result := result + sqr(src[i]-aMean)
    {$endif}
  else
    for i:=0 to N-1 do
      result := result + sqr(src[i*stride]-aMean);
end;

class function TQNNSingleOPS.QNNSqrDistance(const N: integer; const src1, src2: PSingle; const stride: integer): Single;
var i: integer;
begin
  // todo simdify mean
  result := 0;
  if stride=1 then
    for i:=0 to N-1 do
      result := result + sqr(src1[i]-src2[i])
  else
    for i:=0 to N-1 do
      result := result + sqr(src1[i*stride]-src2[i*stride]);
end;

class function TQNNSingleOPS.QNNMaxAbsDiff2(const N: integer; const src1, src2: PSingle; out outSrc1, outSrc2:Single; const stride: integer): Single;
var i: integer;
    ab2
    , ab
    :double;
begin
  // todo simdify mean
  outSrc1 := 0;
  outSrc2 := 0;

  result := 0;
  if stride=1 then
    for i:=0 to N-1 do begin
      ab2 := abs(src1[i]-src2[i]);
      //if src1[i] <> 0 then
      //  ab := abs(ab2/src1[i])
      //else
      //  ab:=ab2;
      //assert((ab<0.01) or (ab2< 0.01), 'at pos '+ intToStr(i));
      if ab2>result then begin
        outSrc1 := src1[i];
        outSrc2 := src2[i];
        result := ab2;
      end
    end
  else
    for i:=0 to N-1 do
      result := math.max(result, abs(src1[i*stride]-src2[i*stride]));
end;

class function TQNNSingleOPS.QNNMaxAbsDiff(const N: integer; const src1, src2: PSingle;
  const stride: integer): Single;
var i: integer;
    ab2
    , ab
    :double;
begin
  // todo simdify mean
  assert(assigned(src1) and assigned(src2), 'ERROR : src1 and src2must be assigned');
  result := 0;
  if stride=1 then
    for i:=0 to N-1 do begin
      ab2 := abs(src1[i]-src2[i]);
      //  ab := abs(ab2/src1[i])
      //else
      //  ab:=ab2;
      //assert((ab<0.01) or (ab2< 0.01), 'at pos '+ intToStr(i));
      if ab2>result then begin
        result := ab2;
      end
    end
  else
    for i:=0 to N-1 do
      result := math.max(result, abs(src1[i*stride]-src2[i*stride]));
end;

class function TQNNSingleOPS.QNNSumAbsDiff(const N: integer; const src1, src2: PSingle; const stride: integer): Single;
var i: integer;
begin
  // todo simdify mean
  result := 0;
  if stride=1 then
    for i:=0 to N-1 do
      result := result + abs(src1[i]-src2[i])
  else
    for i:=0 to N-1 do
      result := result + abs(src1[i*stride]-src2[i*stride]);
end;

class function TQNNSingleOPS.QNNSumAbsDiffScalar(const N: integer; const src: PSingle;
  const aMean: Single; const stride: integer): Single;
var i: integer;
begin
  // todo simdify mean
  result := 0;
  if stride=1 then
    for i:=0 to N-1 do
      result := result + abs(src[i]-aMean)
  else
    for i:=0 to N-1 do
      result := result + abs(src[i*stride]-aMean);
end;

class function TQNNSingleOPS.QNNMean(const N:integer; const src:PSingle; const stride:integer):Single;
begin
  // todo simdify mean
  if n=0 then exit(0);
  result := QNNSum(N, src, stride);
  result := result / N
end;

class function TQNNSingleOPS.QNNVariance(const N:integer; const src:PSingle; const aMean:Single; const stride:integer; const isPopulation:boolean):Single;
begin
  if ((N=1) and not isPopulation) or (N=0) then exit(0);
  result := QNNSumSqrDiff(N, src, aMean, stride);
  if isPopulation then
    result := result / N
  else
    result := result / (N-1)
end;

class procedure TQNNSingleOPS.QNNAdd(const dst, a, b: PSingle; const N: integer);
var i:integer;
begin
  // todo simdify add
  for i:=0 to N-1 do dst[i] := a[i]+b[i]
end;

class procedure TQNNSingleOPS.QNNAddInplace(const dst, a: PSingle; const N: integer);
var i:integer;
begin
  // todo SIMDIFY ADD_inplace
  for i:=0 to N-1 do dst[i] := dst[i] + a[i]
end;

class procedure TQNNSingleOPS.QNNMul(const dst, a, b: PSingle; const N: integer);
var i:integer;
begin
  // todo simdify add
  for i:=0 to N-1 do dst[i] := a[i]*b[i]
end;

class procedure TQNNSingleOPS.QNNMulInplace(const dst, a: PSingle; const N: integer);
var i:integer;
begin
  // todo SIMDIFY ADD_inplace
  for i:=0 to N-1 do dst[i] := a[i]*dst[i]
end;

class procedure TQNNSingleOPS.QNNScale(const dst, src: PSingle; const aScale: Single; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNScale
  if dst=src then
    cblas_scal(N, aScale, dst, 1)
  else for i:=0 to N-1 do
      dst[i] := src[i]*aScale
end;

class procedure TQNNSingleOPS.QNNScaleInplace(const dst: PSingle; const aScale: Single;
  const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNScale
  cblas_scal(N, aScale, dst, 1);
  //for i:=0 to N-1 do
  //    dst[i] := dst[i]*aScale
end;

class procedure TQNNSingleOPS.QNNBias(const dst, src: PSingle; const aBias: Single; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNBias
    for i:=0 to N-1 do
      dst[i] := src[i]+aBias;
end;

class procedure TQNNSingleOPS.QNNBiasInplace(const dst: PSingle; const aBias: Single; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNBias
    for i:=0 to N-1 do
      dst[i] := dst[i]+aBias;
end;

class procedure TQNNSingleOPS.QNNFusedMulAdd(const dst, src, srcM, srcA: PSingle; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNFusedMulAdd
    for i:=0 to N-1 do
      dst[i] := src[i]*srcM[i]+srcA[i]
end;

class procedure TQNNSingleOPS.QNNFusedScaleBias(const dst, src: PSingle; const aScale, aBias: Single; const N: longint);
var i:integer;
begin
  // todo SIMDIFY QNNFusedScaleBias (Scalars)
  {$if defined(CPUX64) and defined(USE_AVX2)}
  sFusedScaleBias_avx2(N, dst, src, aScale, aBias);
  {$else}
  for i:=0 to N-1 do
      dst[i] := src[i]*aScale + aBias
  {$endif}

end;

class procedure TQNNSingleOPS.QNNFusedAddMul(const dst, src, srcA, srcM: PSingle; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNFusedAddMul
    for i:=0 to N-1 do
      dst[i] := (src[i]+srcA[i])*srcM[i]
end;

class procedure TQNNSingleOPS.QNNFusedBiasScale(const dst, src: PSingle; const aBias, aScale: Single; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNFusedScaleBias (Scalars)
  case (2*longint(aBias=0.0)) or longint(aScale=1.0) of
    1 : QNNBias(dst, src, aBias, N);
    2 : QNNScale(dst, src, aScale, N);
    3 : QNNCopy(dst, src, N);
    else
      for i:=0 to N-1 do
        dst[i] := (src[i] + aBias)*aScale
  end;
end;

class procedure TQNNSingleOPS.QNNFusedMulScale(const dst, src1, src2: PSingle;
  const aScale: Single; const N: longint);
var i:integer;
begin
    // todo priority SIMDIFY QNNFusedMulScale (Scalars)
  if aScale=1.0 then
    QNNMul(dst, src1, src2, N)
  else
    {$if defined(CPUX64) and defined(USE_AVX2)}
    sFusedMulScale_avx2(N, dst, src1, src2, aScale);
    {$else}
    for i:=0 to N-1 do
      dst[i] := src1[i]*src2[i]*aScale
    {$endif}
end;

class procedure TQNNSingleOPS.QNNFusedBiasMulScale(const dst, src, srcM: PSingle; const aBias, aScale: Single; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNFusedBiasMulScale (Scalars)
    for i:=0 to N-1 do
      dst[i] := (src[i] + aBias)*srcM[i]*aScale
end;

class procedure TQNNSingleOPS.QNNFusedScaleAdd(const dst, src, srcAdd: PSingle; const aScale: Single; const N: longint);
var i:longint;
begin
  if srcAdd=dst then
    cblas_axpy(N, aScale, src, 1, dst, 1)
  else
    for i:=0 to N-1 do
      dst[i] := aScale*src[i] + srcAdd[i]
end;

class procedure TQNNSingleOPS.QNNFusedBiasAdd(const dst, src, srcA: PSingle;
  const aBias: Single; const N: longint);
var i:integer;
begin
    // todo SIMDIFY QNNFusedBiasAdd (Scalars)
    for i:=0 to N-1 do
      dst[i] := aBias + src[i] + srcA[i]
end;

class function TQNNSingleOPS.QNNDot(const a, b: PSingle; const N: longint): Single;
begin
  result := cblas_dot(N, a, 1, b, 1);
end;


class procedure TQNNSingleOPS.QNNGatedAdd(const dst, gate, proj:psingle; const seq, hidden:integer);
var i:integer;
begin
  // todo gated add [priority SIMDIFY]
  for i:=0 to seq-1 do
    QNNAccMul(dst + i*hidden, gate, proj + i*hidden, hidden);
end;

class procedure TQNNSingleOPS.qscale(N:int64; alpha:single; X:PSingle; incX:int64);  WINAPI;
var i:longint;
begin
  // todo qscale Simdify
  if alpha=1 then exit;
  if incX=1 then
    {$if defined(CPUX64) and defined(USE_AVX2)}
    sScaleInplace_avx2(N, X, alpha)
    {$else}
    for i:=0 to N-1 do
      X[i]:= X[i]*alpha
    {$endif}
  else
    for i:=0 to N-1 do
      X[i*incX] := X[i*incX]* alpha
end;

class procedure TQNNSingleOPS.qaxpy(n:int64; alpha:single; x:PSingle; y:PSingle);
var
  i:longint;
begin
  // todo qaxpy Simdify
    {$if defined(CPUX64) and defined(USE_AVX2)}
    saxpy_avx2(N, alpha, x, y)
    {$else}
    for i:=0 to N-1 do
      y[i]:= alpha*x[i] + y[i]
    {$endif}
end;

class procedure TQNNSingleOPS.qaxpyStrided(n:int64; alpha:single; x:PSingle; incx:int64; y:PSingle; incy:int64); winapi ;
var
  i:longint;
begin
  // todo qaxpy Simdify
  if (incx=1) and (incy=1) then
    {$if defined(CPUX64) and defined(USE_AVX2)}
    saxpy_avx2(N, alpha, x, y)
    {$else}
    for i:=0 to N-1 do
      y[i]:= alpha*x[i] + y[i]
    {$endif}
  else
    for i:=0 to N-1 do
      y[i*incy]:= alpha*x[i*incx] + y[i*incy]
end;

class function TQNNSingleOPS.qdot(N:int64; x:PSingle; y:PSingle):single;
var
  i:longint;
begin
  // todo qdot Simdify

    {$if defined(CPUX64) and defined(USE_AVX2)}
    result := sdot_avx2(N, x, y)
    {$else}
    result := 0;
    for i:=0 to N-1 do
      result := result + x[i]*y[i]
    {$endif}
end;

class function TQNNSingleOPS.qdotStrided(n:int64; x:PSingle; incx:int64; y:PSingle; incy:int64):single; winapi;
var
  i:longint;
begin
  // todo qdot Simdify
  if (incx=1) and (incy=1) then begin
    {$if defined(CPUX64) and defined(USE_AVX2)}
    result := sdot_avx2(N, x, y)
    {$else}
    result := 0;
    for i:=0 to N-1 do
      result := result + x[i]*y[i]
    {$endif}
  end
  else begin
    result := 0;
    for i:=0 to N-1 do
      result := result + x[i*incx]*y[i*incy]
  end;
end;


type prn_t = procedure(const str:pansichar{const m, n, k:longint; Alpha:single; lda, ldb:longint; Beta:single; ldc:longint});cdecl varargs;


{$ifdef _USE_CPP_GEMM}
{$link sgemm2.o}
procedure set_prn(const p:prn_t);winapi;external;
procedure cpp_sgemm(TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; const M, N, K:longint;
  const alpha:single; const A:PSingle; const lda:longint; const B:PSingle; const ldb:longint;
  const beta:single; C:PSingle; const ldc:longint; const ithread:longint = 0; const nthreads:longint = 0); winapi; external;
//procedure cblas_sgemm(layout: CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; const M, N, K:longint;
//                              const alpha:single; const A:PSingle; const lda:longint; const B:PSingle; const ldb:longint;
//                                const beta:single; C:PSingle; const ldc:longint); winapi; external;

//procedure printf(const str:pansichar; const args:array of const);winapi; external 'msvcrt.dll'; overload;

//procedure prn(str:pansichar; const a:array of const{const m, n, k:longint; Alpha:single; lda, ldb:longint; Beta:single; ldc:longint});winapi;
//begin
//  printf(str,  @a[0] {m, n, k, Alpha, lda, ldb, Beta, ldc});
//end;
{$endif}

function CEIL_DIV(const A, B:int64):longword;
begin
  result := (A + B-1) div B
end;

const
  // according to my CPU this is the sweet spot
  TILE_M = 8;
  TILE_N = 8;
  TILE_K = 8;

procedure gemm_nn( const M, N, K:int64;
                   const ALPHA:single;
                   const A:PSingle; const lda:int64;
                   const B:PSingle  ;  const ldb:int64;
                   const BETA:single;
                   const C:PSingle; const ldc:int64
                   );

{$ifdef FPC}
procedure mtile(tm_start:IntPtr; data:pointer);
{$else}
var mtile, ntile:TThreadProcNested;
begin
  mtile := procedure (tm_start:IntPtr; data:pointer)
{$endif}
var
  tm_finish, tk_start, tk_finish, tm, tk, tk_i, tm_i :int64;
begin

  //tm_start := 0;
  //while tm_start < CEIL_DIV(M, TILE_M)*TILE_M do begin
    tm_finish := tm_start + TILE_M;
    if tm_finish>M then tm_finish := M;

    for tm:=tm_start to tm_finish-1 do
      TQNNSingleOps.qscale(N, BETA, C+tm*ldc, 1);

    tk_start := 0;
    while tk_start<K {CEIL_DIV(K, TILE_K)*TILE_K} do begin
      tk_finish := tk_start + TILE_K;
      if tk_finish>K then tk_finish := K;

      tm := tm_start;
      {$if defined(CPUX64) and defined(USE_AVX2)}
      while tm + 4 <= tm_finish do begin
        tk := tk_start;
        while tk + 2 <= tk_finish do begin
          sAxpy_4x2_avx2(A + tm*lda + tk, B + tk*ldb, C + tm*ldc, N, lda, ldb, ldc, ALPHA);
          inc(tk, 2)
        end;
        for tm_i := tm to tm + 3 do
          for tk_i := tk to tk_finish-1 do
            TQNNSingleOps.qaxpy(N, ALPHA*A[tm_i*lda + tk_i], B + tk_i*ldb, C + tm_i*ldc);

        inc(tm, 4)
      end;
      {$endif}
      while tm < tm_finish do begin
        for tk := tk_start to tk_finish-1 do
          TQNNSingleOps.qaxpy(N, ALPHA*A[tm*lda + tk], B + tk*ldb, C + tm*ldc);
        inc(tm)
      end;
      inc(tk_start, TILE_K)
    end;
    //inc(tm_start, TILE_M)
  //end;
end;

{$ifdef FPC}
procedure ntile(tn_start:IntPtr; data:pointer);
{$else}
  ntile := procedure (tm_start:IntPtr; data:pointer)
{$endif}
var
  tn_span, tn_finish, tk_start, tk_finish, tm, tk, tk_i, tm_i :int64;
begin

  //tm_start := 0;
  //while tm_start < CEIL_DIV(M, TILE_M)*TILE_M do begin
    tn_finish := tn_start + TILE_N;
    if tn_finish>N then tn_finish := N;
    tn_span := tn_finish - tn_start;

    for tm:=0 to M-1 do
      TQNNSingleOps.qscale(tn_span, BETA, C+tm*ldc + tn_start, 1);

    tk_start := 0;
    while tk_start<K {CEIL_DIV(K, TILE_K)*TILE_K} do begin
      tk_finish := tk_start + TILE_K;
      if tk_finish>K then tk_finish := K;

      tm := 0;
      {$if defined(CPUX64) and defined(USE_AVX2)}
      while tm + 4 <= M do begin
        tk := tk_start;
        while tk + 2 <= tk_finish do begin
          sAxpy_4x2_avx2(A + tm*lda + tk, B + tk*ldb + tn_start, C + tm*ldc + tn_start, tn_span, lda, ldb, ldc, ALPHA);
          inc(tk, 2)
        end;
        for tm_i := tm to tm + 3 do
          for tk_i := tk to tk_finish-1 do
            TQNNSingleOps.qaxpy(tn_span, ALPHA*A[tm_i*lda + tk_i], B + tk_i*ldb + tn_start, C + tm_i*ldc + tn_start);

        inc(tm, 4)
      end;
      {$endif}
      for tm_i := tm to M-1 do
        for tk := tk_start to tk_finish-1 do
          TQNNSingleOps.qaxpy(tn_span, ALPHA*A[tm_i*lda + tk], B + tk*ldb + tn_start, C + tm_i*ldc + tn_start);
      inc(tk_start, TILE_K)
    end;
    //inc(tm_start, TILE_M)
  //end;
end;

var i:Int64;
{$ifdef fpc}
begin
{$endif}

  {$ifdef USE_MULTITHREADING}
  if (M>N) or (N<$20000)   then
    mp.&For(mtile, 0, CEIL_DIV(M, TILE_M)*TILE_M, nil, TILE_M)
  else
    mp.&For(ntile, 0, CEIL_DIV(N, TILE_N)*TILE_N, nil, TILE_N);
  {$else}
  i:=0;
  while i<CEIL_DIV(M, TILE_M)*TILE_M-1 do begin
    tile(i, nil);
    inc(i, TILE_M)
  end
  {$endif}
end;

procedure gemm_nt( const M, N, K:int64;
                   const ALPHA:single;
                   const A:PSingle; const lda:int64;
                   const B:PSingle  ;  const ldb:int64;
                   const BETA:single;
                   const C:PSingle; const ldc:int64
                   );

{$ifdef FPC}
procedure mtile(tm_start:IntPtr; data:pointer);
{$else}
var mtile:TThreadProcNested;
begin
  mtile := procedure (tm_start:IntPtr; data:pointer)
{$endif}
var
  tm_finish, tn_start, tn_finish, tm, tn
  //, tk_start, tk_finish, k_span, n_span
     :int64;
  a_part : Single;
  AA, BB, CC : PSingle;
  c_result : array[0..TILE_M*TILE_N-1] of single;
begin

  //tm_start := 0;
  //while tm_start < CEIL_DIV(M, TILE_M)*TILE_M do begin
    tm_finish := tm_start + TILE_M;
    if tm_finish>M then tm_finish := M;

    for tm:=tm_start to tm_finish-1 do
      TQNNSingleOps.qscale(N, BETA, C+tm*ldc, 1);

    tn_start := 0;
    while tn_start<N{CEIL_DIV(N, TILE_N)*TILE_N} do begin
      tn_finish := tn_start + TILE_N;
      if tn_finish>N then tn_finish := N;

      // 4x4 AVX2 blocks: 4 rows of A x 4 columns of B per call
      tm := tm_start;
      {$if defined(CPUX64) and defined(USE_AVX2)} // todo sdot_4x4_avx2 produces wrong values on posix, revisiting later
      while tm + 4 <= tm_finish do begin
        CC := C + tm*ldc;
        tn := tn_start;
        while tn + 4 <= tn_finish do begin
          sDot_4x4_avx2(A + tm*lda, B + tn*ldb, CC + tn, K, lda, ldb, ldc, ALPHA);
          inc(tn, 4)
        end;
        // tail columns of these 4 rows
        while tn < tn_finish do begin
          a_part := ALPHA*TQNNSingleOps.qdot(K, A + tm*lda, B + tn*ldb);
          CC[tn] := CC[tn] + a_part;
          inc(tn)
        end;
        inc(tm, 4)
      end;
      {$endif}
      // remaining 1..3 rows: original per-row path
      while tm < tm_finish do begin
        CC := C + tm*ldc;
        tn := tn_start;
        {$if defined(CPUX64) and defined(USE_AVX2)}
        while tn + 4 <= tn_finish do begin
          sDot_x4_avx2(A + tm*lda, B + tn*ldb, CC + tn, K, ldb, ALPHA);
          inc(tn, 4)
        end;
        {$endif}
        while tn < tn_finish do begin
          a_part := ALPHA*TQNNSingleOps.qdot(K, A + tm*lda, B + tn*ldb);
          CC[tn] := CC[tn] + a_part;
          inc(tn)
        end;
        inc(tm)
      end;
      inc(tn_start, TILE_N)
    end;
  //  inc(tm_start, TILE_M)
  //end;
end;
var i:int64;
{$ifdef fpc}
begin
{$endif}
  //TQNNSingleOPS.cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, alpha, A, lda, B, ldb, BETA, C, ldc);
  //exit;
  {$ifdef USE_MULTITHREADING}
  mp.&For(mtile, 0, CEIL_DIV(M, TILE_M)*TILE_M, nil, TILE_M);
  {$else}
  i:=0;
  while i<CEIL_DIV(M, TILE_M)*TILE_M-1 do begin
    tile(i, nil);
    inc(i, TILE_M)
  end
  {$endif}
end;

procedure gemm_tn(const M ,N ,K : int64;
                   const ALPHA:single; const A:PSingle; const lda: int64;
                   const B:PSingle; const ldb:int64;
                   const BETA:single; const C:PSingle; const ldc:int64);

{$ifdef FPC}
procedure tile(tm_start:IntPtr; data:pointer);
{$else}
var tile:TThreadProcNested;
begin
  tile := procedure (tm_start:IntPtr; data:pointer)
{$endif}
var
  tm_finish, tk_start, tk_finish, tm, tk :int64;
  AA:PSingle;
begin
  //tm_start := 0;
  //while tm_start < CEIL_DIV(M, TILE_M)*TILE_M do begin
    tm_finish := tm_start + TILE_M;
    if tm_finish>M then tm_finish := M;

    for tm:=tm_start to tm_finish-1 do
      TQNNSingleOps.qscale(N, BETA, C+tm*ldc, 1);

    tk_start := 0;
    while tk_start<K {CEIL_DIV(K, TILE_K)*TILE_K} do begin
      tk_finish := tk_start + TILE_K;
      if tk_finish>K then tk_finish := K;

      for tk := tk_start to tk_finish-1 do begin
        AA := A + tk*lda;
        for tm := tm_start to tm_finish-1 do begin
          TQNNSingleOps.qaxpy(N, ALPHA*AA[tm], B + tk*ldb, C + tm*ldc);
        end;
      end;

      inc(tk_start, TILE_K)
    end;
    //inc(tm_start, TILE_M)
  //end;
end;

var i:Int64;
{$ifdef fpc}
begin
{$endif}

  {$ifdef USE_MULTITHREADING}
  mp.&For(tile, 0, CEIL_DIV(M, TILE_M)*TILE_M, nil, TILE_M);
  {$else}
  i:=0;
  while i<CEIL_DIV(M, TILE_M)*TILE_M-1 do begin
    tile(i, nil);
    inc(i, TILE_M)
  end
  {$endif}
end;

// a naive gemm used only for comparizon and testing!
procedure test_gemm(Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
  alpha:single; A:PSingle; lda:int64; B:PSingle; ldb:int64; beta:single; C:PSingle; ldc:int64); WINAPI;

{$ifdef FPC}
procedure gemm_thread(const start, finish: IntPtr; const data:pointer);
{$else}
var gemm_thread:TGroupProcNested;
begin
  gemm_thread := procedure(const start, finish: IntPtr; const data:pointer)
{$endif}
var
  //start, finish,
    mm, nn ,kk : longint;
  a_part : single;
  AA, BB, CC : PSingle;
  idx : IntPtr;
begin

  assert((order=CblasRowMajor) and not((TransA=CblasTrans) and (TransB=CblasTrans)),'ERROR : Operation is not supported using the provided arguments!');

  if (transA=CblasNoTrans) and (transB=CblasNoTrans)then begin
    for idx :=start to finish do begin
      CC := C + idx*ldc;
      AA := A + idx*lda;
      for kk:=0 to N-1 do CC[kk] := CC[kk]*BETA;
      for kk:= 0 to K-1 do begin
        a_part := ALPHA*AA[kk];
        for nn:=0 to N-1 do
          CC[nn] := CC[nn] + a_part*B[kk*ldb + nn];
      end;
    end;
    exit;
  end;
  if (transA=CblasNoTrans) and (transB=CblasTrans)then begin
    for idx:=start to finish do begin
      CC := C + idx*ldc;
      AA := A + idx*lda;
      for kk:=0 to N-1 do CC[kk] := CC[kk]*BETA;
      for nn := 0 to N-1 do begin
          BB := B + nn*ldb;
          a_part := 0.0;
          for kk:=0 to K-1 do begin
            a_part := a_part + AA[kk]*BB[kk];
          end;
          CC[nn] := CC[nn] + ALPHA*a_part;
      end;
    end;
    exit
  end;
  if (transA=CblasTrans) and (transB=CblasNoTrans)then begin
    for idx :=start to finish do begin
      CC := C + idx*ldc;
      for kk:=0 to N-1 do CC[kk] := CC[kk]*BETA;
      for kk:=0 to K-1 do begin
        a_part := ALPHA*A[kk*lda + idx];
        BB := B + kk*ldb;
        for nn:=0 to N-1 do begin
          CC[nn] := CC[nn] + a_part*BB[nn]
        end;
      end;
    end;
    exit;
  end;
end;
{$ifdef FPC}
begin
{$endif}

    // naive GEMM
    {$if defined(USE_MULTITHREADING)}
    mp.&For(gemm_thread, 0, M-1);
    {$else}
    gemm_thread(0, M-1, nil);
    {$endif}
end;

class procedure TQNNSingleOPS.qgemm(Order:CBLAS_ORDER; TransA:CBLAS_TRANSPOSE; TransB:CBLAS_TRANSPOSE; M:int64; N:int64; K:int64;
  alpha:single; A:PSingle; lda:int64; B:PSingle; ldb:int64; beta:single; C:PSingle; ldc:int64); WINAPI;

var tmp:TArray<single>;
begin
  // todo qgemm Simdify
  assert((order=CblasRowMajor) and not((TransA=CblasTrans) and (TransB=CblasTrans)),'ERROR : Operation is not supported using the provided arguments!');

  if (transA=CblasNoTrans) and (transB=CblasNoTrans) then begin
    //setLength(tmp, N*K);
    //QNNMatTranspose(pointer(tmp), B, K, N, ldb);
    //gemm_nt(M, N, K, ALPHA, A, lda, pointer(tmp), K , BETA, C, ldc);
    //setLength(tmp, 0)
    gemm_nn(M, N, K, ALPHA, A, lda, B, ldb , BETA, C, ldc)
  end
  else
  if (transA=CblasNoTrans) and (transB=CblasTrans) then
    gemm_nt(M, N, K, ALPHA, A, lda, B, ldb , BETA, C, ldc)
  else
  if (transA=CblasTrans) and (transB=CblasNoTrans) then
    gemm_tn(M, N, K, ALPHA, A, lda, B, ldb , BETA, C, ldc)
  else
  exit;
end;

function MIN(const a, b:longint):longint;inline;
begin
  if a>b then exit(b) else exit(a)
end;

// the following initial attempt to optimize GEMM through wraptiling didn't work commenting for later revisit
(*
procedure gemm1_nn(const M, N, K:longint; const alpha:single; const A:PSingle; const lda:longint; const B:PSingle; const ldb : longint; const BETA:Single; C:PSingle; const ldc:longint);
const
  BN = 128;
  BM = 128;
  WARPSIZE = 32; // warpSize is not constexpr

  NUM_THREADS = 128;
  BK = 16;
  WN = 64;
  WM = 64;
  WNITER = 4;
  TN = 4;
  TM = 8;
  NUM_WARPS = NUM_THREADS div 32;  // = 4

  rowStrideA = (NUM_THREADS * 4) div BK;  // 32
  rowStrideB = NUM_THREADS div (BN div 4);  // 4

  //the warp subtile
  WMITER = (WM * WN) div (WARPSIZE * TM * TN * WNITER); // = 1
  WSUBM = WM div WMITER; // 64/2=32
  WSUBN = WN div WNITER; // 32/2=16

type
  TWorkGroup = record
    x, y:longint
  end;
  TAA = array[0..BM*BK-1] of single;
  TBB = array[0..BK*BN-1] of single;
  TThreadresults = array[0..WMITER * TM * WNITER * TN-1] of single;

var workSize, localSize : TWorkGroup;

    NUM_WORKGROUPS : longint;

procedure loadFromGmem(var AA:TAA; var BB: TBB; const cCol, cRow, Ai, Bi, innerRowA, innerColA, innerRowB, innerColB:longint);
var
  kk, offset, mm, nn, _a, _is, id, i:longint;
begin
  kk := cRow*BK + innerColA * 4;
  offset := 0;
  while offset + rowStrideA <= BM do begin  //cRow             * BK
    mm := cRow*BM + innerRowA + offset;
    _a := Ai + (innerRowA + offset) * lda + innerColA * 4;   // (A + gl_WorkGroupID.y * 16) + (offset + (localX / 4)) * lda + (localX %4) * 4

    for i:=0 to 3 do begin
      if (kk + i < K) and (mm < M) then
        AA[(innerColA * 4 + i) * BM + innerRowA + offset] := A[_a+i]
      else
        AA[(innerColA * 4 + i) * BM + innerRowA + offset] := 0.0;
    end;
    inc(offset, rowStrideA);
  end;
  nn := cCol*BN + innerColB*4;
  offset := 0;
  while offset + rowStrideB <= BK do begin // offset + 4 <= 16; offset += 4
    //if (Bi + innerRowB + offset >= K) break;                                   //cCol             * BN
    _is := Bi + (innerRowB + offset) * ldb  + innerColB * 4;      // (B + gl_WorkGroupID.x * 128) + (offset + (localX / 32)) * ldb + (localX % 32) * 4
    id  := (innerRowB + offset) * BN + innerColB * 4;
    //move(B[_is], BB[id], MIN(4, N-nn)*sizeof(single));
    for i:=0 to 3 do begin
      if nn + i < N then
        BB[id + i] := B[_is + i]
      else
        BB[id + i] := 0.0;
    end;
    inc(offset, rowStrideB);
  end
end;

procedure processFromSmem(var threadResults:TThreadResults; const AA:TAA; const BB:TBB ;const warpRow, warpCol, threadRowInWarp, threadColInWarp: longint);
var
  // we cache into registers on the warptile level
  //1      X 8
  regM : array[0..WMITER * TM-1] of single;
  //4      X 4
  regN : array[0..WNITER * TN-1] of single;
  dotIdx, wSubRowIdx, wSubColIdx, resIdxM, resIdxN, i:longint;
  CC, a_part : single;
  cc_ptr : Psingle;
begin


  for dotIdx := 0 to BK-1 do begin
    // populate registers for whole warptile
    for wSubRowIdx := 0 to WMITER-1 do begin
      //move(AA[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM + threadRowInWarp * TM], regM[wSubRowIdx * TM], TM*sizeOf(single));
      for i := 0 to TM-1 do
        //regM.ar[wSubRowIdx * TM + i] = As[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM + threadRowInWarp * TM + i];
        regM[wSubRowIdx * TM + i] := AA[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM + threadRowInWarp * TM + i];
    end;
    for wSubColIdx := 0 to WNITER-1 do begin
      //move(BB[(dotIdx * BN) + warpCol * WN + wSubColIdx * WSUBN + threadColInWarp * TN], regN[wSubColIdx * TN], TN*sizeOf(single));
      for i := 0 to TN-1 do
        //regN.ar[wSubColIdx * TN + i] = Bs[(dotIdx * BN) + warpCol * WN + wSubColIdx * WSUBN + threadColInWarp * TN + i];
        regN[wSubColIdx * TN + i] := BB[(dotIdx * BN) + warpCol * WN + wSubColIdx * WSUBN + threadColInWarp * TN + i];
    end;

    // execute warptile matmul
    for wSubRowIdx := 0 to WMITER-1 do begin
      for wSubColIdx := 0 to WNITER-1 do begin
        // calculate per-thread results
        for resIdxM := 0 to TM-1 do begin
          //a_part := regM[wSubRowIdx * TM + resIdxM];
          //TQNNSingleOPS.qaxpy(TN, a_part,  @regN[wSubColIdx * TN], @threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) + (wSubColIdx * TN)]);
          for resIdxN := 0 to TN-1 do begin
            //CC := threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) + (wSubColIdx * TN) + resIdxN];
            //threadResults.ar[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) + (wSubColIdx * TN) + resIdxN] += regM.ar[wSubRowIdx * TM + resIdxM] * regN.ar[wSubColIdx * TN + resIdxN];
            threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) + (wSubColIdx * TN) + resIdxN] := threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) + (wSubColIdx * TN) + resIdxN] + regM[wSubRowIdx * TM + resIdxM] * regN[wSubColIdx * TN + resIdxN];
          end;
        end
      end
    end
  end
end;

procedure localWorkgroup(idx:IntPtr; data:pointer);
var
  cRow, cCol : longint;
  AA : TAA;
  BB : TBB;

procedure workItem(idx:longint);
var
  x, y, warpIdx, warpRow, warpCol
  , threadIdxInWarp, threadColInWarp, threadRowInWarp
  , innerRowA, innerRowB, innerColA, innerColB
  , wtile, wSubRowIdx, wSubColIdx, resIdxM, resIdxN, bkIdx
  , Ai, Bi, Ci, i, j, mm, nn, _is, currentM, currentN:longint;
  threadResults : TThreadResults;
begin
  x := idx mod localSize.x;
  y := idx div localSize.y;
  warpIdx := x div WARPSIZE; // the warp this thread is in
  warpCol := warpIdx mod (BN div WN);
  warpRow := warpIdx div (BN div WN);

  threadIdxInWarp := x mod WARPSIZE;         // [0, 31]
  threadColInWarp := threadIdxInWarp mod (WSUBN div TN); // i%(16/4)
  threadRowInWarp := threadIdxInWarp div (WSUBN div TN); // i/4

  Ai := cRow * BM * lda;
  Bi := cCol * BN;
  // Move C_ptr to warp's output tile
  Ci := (cRow * BM + warpRow * WM) * ldc + cCol * BN + warpCol * WN;

  // calculating the indices that this thread will load into SMEM
  // we'll load 128bit / 32bit = 4 elements per thread at each step
  innerRowA := x div (BK div 4);
  innerColA := x mod (BK div 4);
  innerRowB := x div (BN div 4);
  innerColB := x mod (BN div 4);
  threadResults := default(TThreadresults);
  //ZeroMemory(@threadResults[0], length(threadResults)*sizeOf(single));
  bkIdx := 0;
  while bkIdx < K do begin
    loadFromGmem(AA, BB, cCol, cRow, Ai, Bi, innerRowA, innerColA, innerRowB, innerColB);
    //barrier();
    processFromSmem(threadResults, AA, BB,  warpRow, warpCol, threadRowInWarp, threadColInWarp);
    inc(Ai, BK);     // move BK columns to right
    inc(Bi, BK * ldb); // move BK rows down
    //barrier();
    inc(bkIdx, BK)
  end;

  // write out the results            // 1
  for wSubRowIdx := 0 to WMITER-1 do begin
                                         //4
    for wSubColIdx := 0 to WNITER-1 do begin
      // move C pointer to current warp subtile
      wtile := Ci + (wSubRowIdx * WSUBM) * ldc + wSubColIdx * WSUBN;
      //                               8
      for resIdxM := 0 to TM-1 do begin
        currentM := threadRowInWarp * TM + resIdxM;
        mm := cRow * BM + warpRow * WM + wSubRowIdx * WSUBM + currentM;
        if mm >= M then break;
        resIdxN := 0;                               //4
        while resIdxN < TN do begin
          currentN := threadColInWarp * TN + resIdxN;
          nn       := cCol * BN + warpCol * WN + wSubColIdx * WSUBN + currentN;
          _is      := wtile + currentM * ldc + currentN;
          // perform GEMM update in reg
          // load C vector into registers
          i := (wSubRowIdx * TM + resIdxM) * (WNITER * TN) + wSubColIdx * TN + resIdxN;
	  // write back
	  //[[unroll]]
          j:=0;
          while (j<4) and (nn+j< N) do begin //if nn + j < N then
            //if (n + j < N)
	      C[_is + j] := ALPHA * threadResults[i + j] + BETA * C[_is + j];
              inc(j)
	  end;
          inc(resIdxN, 4)
        end
      end
    end
  end


end;

var
  i : longint;
begin
  cRow := idx div workSize.y;
  cCol := idx mod workSize.x;
  AA := default(TAA); BB := default(TBB);

  for i := 0 to localSize.y*localSize.x-1 do
    workItem(i)
end;
var i:longint;
begin
  localSize.x:=NUM_THREADS; localSize.y := 1;
  workSize.x:=CEIL_DIV(CEIL_DIV(N, BN), localSize.x);
  workSize.y:=CEIL_DIV(CEIL_DIV(M, BM), localSize.y);

  NUM_WORKGROUPS := workSize.y*workSize.x;
  mp.&For(localWorkgroup, 0, NUM_WORKGROUPS);
  //for i:=0 to NUM_WORKGROUPS-1 do begin
  //  localWorkgroup(i, nil);
  //end;
  //wrapTiling(M, N, K, ALPHA, A, 0, lda, vkB.buffer, 0, ldb, BETA, vkC.buffer, 0, ldc,
  //                               CEIL_DIV(N, BN), CEIL_DIV(M, BM))
end;
*)

class function TQNNSingleOPS.qasum(n:int64; x:PSingle; incx:int64):Single; winapi ;
var
  i:longint;
begin
  result := 0;
  if incx=1 then
    for i:=0 to n-1 do
      result := result + abs(x[i])
  else
    for i:=0 to n-1 do
      result := result + abs(x[i*incx])
end;

class procedure TQNNSingleOPS.QNNAccAdd(const dst, a, b: PSingle; const N: integer);
var i:integer;
begin
  // todo simdify accadd
  for i:=0 to N-1 do dst[i] := dst[i] + a[i] + b[i]
end;

class procedure TQNNSingleOPS.QNNAccMul(const dst, a, b: PSingle; const N: integer);
var i:integer;
begin
  // todo simdify accmul
  for i:=0 to N-1 do
    dst[i] := dst[i] + a[i]*b[i]
end;

class procedure TQNNSingleOPS.QNNMatMulNN(const C, A, B: TMemoryBlock; const M, K, N: integer);
begin
  assert((A.count>=M*K) or (assigned(A.DataPtr) and (A.count=0)), 'ERROR : QNNMatMul out of bound [A]');
  assert((B.count>=K*N) or (assigned(B.dataPtr) and (B.count=0)), 'ERROR : QNNMatMul out of bound [B]');
  assert((C.count>=M*N) or (assigned(C.dataPtr) and (C.count=0)), 'ERROR : QNNMatMul out of bound [C]');
    cblas_gemm(CBLASRowMajor, CBLASNoTrans, CBLASNoTrans
    , M, N, K, 1
    , A, K
    , B, N
    , 0
    , C, N);
end;

class procedure TQNNSingleOPS.QNNMatMulNT(const C, A, B: TMemoryBlock; const M, K, N: integer);
begin
  assert((A.count>=M*K) or (assigned(A.DataPtr) and (A.count=0)), 'ERROR : QNNMatMul out of bound [A]');
  assert((B.count>=N*K) or (assigned(B.dataPtr) and (B.count=0)), 'ERROR : QNNMatMul out of bound [B]');
  assert((C.count>=M*N) or (assigned(C.dataPtr) and (C.count=0)), 'ERROR : QNNMatMul out of bound [C]');
    cblas_gemm(CBLASRowMajor, CblasNoTrans, CBLASTrans
    , M, N, K, 1
    , A, K
    , B, K
    , 0
    , C, N);
end;

class procedure TQNNSingleOPS.QNNMatMulTN(const C, A, B: TMemoryBlock; const M, K, N: integer);
begin
  assert((A.count>=K*M) or (assigned(A.DataPtr) and (A.count=0)), 'ERROR : QNNMatMul out of bound [A]');
  assert((B.count>=N*K) or (assigned(B.dataPtr) and (B.count=0)), 'ERROR : QNNMatMul out of bound [B]');
  assert((C.count>=M*N) or (assigned(C.dataPtr) and (C.count=0)), 'ERROR : QNNMatMul out of bound [C]');
    cblas_gemm(CBLASRowMajor, CblasTrans, CBLASNoTrans
    , M, N, K, 1
    , A, K
    , B, K
    , 0
    , C, N);
end;

class procedure TQNNSingleOPS.QNNMatTranspose(const dst, src: PSingle;
  const srcRows, srcCols: longint; srcStride: longint; dstStride: longint);
const TBLK = 32;
var
  //i, k0, n0, tk, nj: NativeInt;
  c, r:longint;
begin

  if srcStride=0 then srcStride := srcCols;
  if dstStride=0 then dstStride := srcRows;
  for c:=0 to srcCols-1 do
    for r:=0 to srcRows-1 do
      dst[c*dstStride + r] := src[r*srcStride + c]
  //
  //k0 := 0;
  //while k0<srcRows do begin
  //  n0 := 0;
  //  while n0<srcCols do begin
  //    for tk := k0 to k0+TBLK-1 do begin
  //      if tk>=srcRows then break;
  //      for nj := n0 to n0+TBLK-1 do
  //        if nj<srcCols then
  //          dst[nj*dstStride + tk] := src[tk*srcStride + nj];
  //    end;
  //    inc(n0, TBLK)
  //  end;
  //  inc(k0, TBLK)
  //end;

  //k0 := 0;
  //while k0+TBLK<=srcRows do begin                       // full k-blocks
  //  n0 := 0;
  //  while n0+TBLK<=srcCols do begin                     // full n-blocks
  //    for tk := 0 to TBLK-1 do
  //      for nj := 0 to TBLK-1 do
  //        dst[(n0+nj)*dstStride + (k0+tk)] := src[(k0+tk)*srcStride + (n0+nj)];
  //    inc(n0, TBLK)
  //  end;
  //  if n0<srcCols then begin                            // tail columns
  //    for tk := k0 to k0+TBLK-1 do
  //      for nj := n0 to srcCols-1 do
  //        dst[nj*dstStride + tk] := src[tk*srcStride + nj];
  //  end;
  //  inc(k0, TBLK)
  //end;
  //if k0<srcRows then begin                              // tail rows
  //  n0 := 0;
  //  while n0+TBLK<=srcCols do begin
  //    for tk := k0 to srcRows-1 do
  //      for nj := 0 to TBLK-1 do
  //        dst[(n0+nj)*dstStride + tk] := src[tk*srcStride + (n0+nj)];
  //    inc(n0, TBLK)
  //  end;
  //  for tk := k0 to srcRows-1 do                        // bottom-right corner
  //    for nj := n0 to srcCols-1 do
  //      dst[nj*dstStride + tk] := src[tk*srcStride + nj];
  //end;

end;

class procedure TQNNSingleOPS.QNNLinear(const dst, x, W, B: PSingle; const seqLen, inDIM,
  outDIM: integer);
var i: integer;
begin
  cblas_gemm(CblasRowMajor, CblasNoTrans, CblasTrans,
              seqLen, outDIM, inDIM,
              1.0, x, inDIM, W, inDIM,
              0.0, dst, outDIM);

  (* Add bias if present *)
  if assigned(b) then
    for i := 0 to seqLen-1 do
       QNNAddInplace(dst + i*outDIM, B, outDIM)
end;

class procedure TQNNSingleOPS.QNNLinearNoBias(const dst, x, W: PSingle; const seqLen, inDIM, outDIM: integer);
begin
  cblas_gemm(CblasRowMajor, CblasNoTrans, CblasTrans,
              seqLen, outDIM, inDIM,
              1.0, x, inDIM, W, inDIM,
              0.0, dst, outDIM);
end;

class procedure TQNNSingleOPS.QNNLinearNoBias_BF16(const dst, x: PSingle; const W: PBF16; const seqLen, inDIM, outDIM: integer);
begin
  //if assigned(cblas_sbgemm) then
  //  cblas_sbgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
  //            seqLen, outDIM, inDIM,
  //            1.0,
  //            x, inDIM,
  //            W, inDIM,
  //            0.0,
  //            dst, outDIM)
  //else
  begin
    if length(workspace) < inDIM*outDIM then
      setLength(workspace, inDIM*outDIM);
    BF16ToSingle(inDIM*outDIM, W, pointer(workspace));
    QNNLinearNoBias(dst, x, pointer(workspace), seqLen, inDIM, outDIM);
  end
end;

class procedure TQNNSingleOPS.QNNIm2Col(const aChannels, aHeight, aWidth, kernelHeight,
  kernelWidth, padHeight, padWidth, strideY, strideX, dilationY,
  dilationX: integer; const im: PSingle; const col: PSingle;
  const imOffset: integer; const colOffset: integer; const MultiThread: boolean
  );
var
  channel, output_h, output_w, channel_size, out_channel_size, kernel_size: integer;
  {$ifdef FPC}
  procedure i2c_ext(idx:IntPtr; ptr:Pointer);
  {$else}
  i2c_ext: TThreadProcNested;
begin
  //{$ifdef USE_TELEMETRY} if benchmark then metrics.ops.start(opIm2colExt);{$endif}
  i2c_ext := procedure(idx: IntPtr; ptr: Pointer)
  {$endif}
  var
    kernel_row, kernel_col, output_col, output_row, input_row, input_col, i, first, last: NativeInt;
    d_im, d_col: PSingle;
  begin
    d_im := im + imOffset + channel_size * idx;
    d_col := col + colOffset + kernel_size * out_channel_size * idx;
    for kernel_row := 0 to kernelHeight - 1 do
      for kernel_col := 0 to kernelWidth - 1 do
        begin
          //fillChar(d_col^, output_w*output_h*sizeOf(single), #0);
          input_row := -padHeight{temp} + kernel_row * dilationY;
          for output_row := 0 to output_h - 1 do  begin
            if (NativeUInt(input_row) < NativeUInt(aHeight)) then begin
              input_col := -padWidth{temp} + kernel_col * dilationX;
              FillChar(d_col^, output_w*SizeOf(Single), #0);
              first := 0;
              if input_col < 0 then
                  first := (-input_col + strideX - 1) div strideX;
              if (aWidth-1 >= input_col) then
                  last := min(output_w-1, (aWidth-1-input_col) div strideX)
              else
                  last := -1;
              if (last >= first) then
                QNNCopyStrided(d_col + first, 1, d_im + input_row*aWidth + first*strideX + input_col, strideX, last-first+1);
            end else
              //FillChar(d_col^, output_w*SizeOf(Single), #0)
              ;
            Inc(d_col, output_w);
            Inc(input_row, strideY);
          end;
        end;
  end;

  {$ifdef FPC}
begin
  {$endif}

  output_w := (aWidth + 2 * padWidth - (dilationX * (kernelWidth - 1) + 1)) div strideX + 1;
  output_h := (aHeight + 2 * padHeight - (dilationY * (kernelHeight - 1) + 1)) div strideY + 1;
  channel_size := aHeight * aWidth;
  out_channel_size := output_w * output_h;
  kernel_size := kernelWidth * kernelHeight;
  {$ifdef USE_MULTITHREADING}
  if MultiThread then
    mp.&for(i2c_ext, 0, aChannels{, @p})
  else
  for channel:=0 to aChannels-1 do
      i2c_ext(channel,{@p}nil);
  {$else}
  for channel := 0 to aChannels - 1 do
    i2c_ext(channel,{@p}nil);
  {$endif}
  //{$ifdef USE_TELEMETRY} if benchmark then metrics.ops.finish(opIm2colExt);{$endif}
end;

class procedure TQNNSingleOPS.QNNIm2ColStridedBatched(const aChannels, aHeight, aWidth,
  kernelHeight, kernelWidth, padHeight, padWidth, strideY, strideX, dilationY,
  dilationX: integer; const im: PSingle; const imStride, imOffset: integer;
  const col: PSingle; const colStride, colOffset: integer;
  const batch: integer);
var b : NativeInt; mt:boolean;

{$ifdef FPC}
  procedure i2c(idx:IntPtr; ptr:Pointer);
{$else}
  i2c : TThreadProcNested;
begin
  i2c := procedure (idx:IntPtr; ptr:Pointer)
{$endif}
  begin
    QNNIm2Col(
      aChannels, aHeight, aWidth,
      kernelHeight, kernelWidth, padHeight, padWidth,
      strideY, strideX, dilationY, dilationX, im+idx*imStride, col+idx*colStride, imOffset, colOffset, mt);
  end;
{$ifdef FPC}
begin
{$endif}
  mt := batch=1;
  {$ifdef USE_MULTITHREADING}
  if not mt then
    mp.&For(i2c, 0, batch, nil)
  else
  {$endif}
  for b:=0 to batch-1 do
    QNNIm2Col(
      aChannels, aHeight, aWidth,
      kernelHeight, kernelWidth, padHeight, padWidth,
      strideY, strideX, dilationY, dilationX,
      im + b*imStride,
      col + b*colStride, imOffset, colOffset,
      mt);
end;

{.$define USE_IM2Col}
class procedure TQNNSingleOPS.QNNConv2d(const dst, src, weights, bias: PSingle; const in_ch,
  out_ch, H, W, kH, kW, stride, padding: longint; const batch: longint);
const MAX_COL_SIZE = 256 * 1024 * 1024;
  DILATION = 1;
var
  outW, outH, kSize, imColSize, filters, outImgSize
  , k, inVolume, b, c, strideA, strideB, strideC: integer;
  workspacePtr : PSingle;
{$if defined(USE_NAIVE)}
procedure kernel(idx:IntPtr; data:pointer);
var
  oc, oh, ow, ic, kernel_row, kernel_col, ih, iw, in_idx, w_idx, out_idx:longint;
  sum : Single;
  SS, WW, DD : PSingle;
begin
  SS := src; WW := weights; DD := dst;
  oc := idx div outH;
  oh := idx mod outH;
  for ow := 0 to outW-1 do begin
      if assigned(bias) then sum := bias[oc] else sum := 0.0;
      for ic := 0 to in_ch-1 do
          for kernel_row := 0 to kH-1 do
              for kernel_col := 0 to KW-1 do begin
                  ih := oh * stride - padding + kernel_row*dilation;
                  iw := ow * stride - padding + kernel_col*dilation;

                  if (ih >= 0) and (ih < H) and (iw >= 0) and (iw < W) then begin
                      in_idx := b * in_ch * H * W + ic * H * W + ih * W + iw;
                      w_idx  := oc * in_ch * kH * kW + ic * kH * kW + kernel_row * kW + kernel_col;
                      sum := sum + SS[in_idx] * WW[w_idx];
                  end;
              end;

      out_idx := b * out_ch * outH * outW + oc * outH * outW + oh * outW + ow;
      DD[out_idx] := sum;
  end;
end;

var
  i:longint;
{$else}
    col_size, {max_col_size, tile_col_size,} row_size: IntPtr;
    col, col2: TMemoryBlock;
    col_ptr, in_b, out_b, out_tile, out_ch_ptr: PSingle;
    tile_rows, tile_start, tile_end, tile_h, tile_pixels,
      col_row, ic, kernel_row, kernel_col, oh, ow, ih, iw, {col_idx, }oc, i, outSpatial,
      input_col, first, last: longint;
    b_val: single;
{$endif}
begin
  assert(assigned(dst) and assigned(src) and assigned(weights), 'ERROR : dst, src and weights must be assigned');

  outH := (H + 2 * padding - (kH-1)*dilation - 1) div stride + 1;
  outW := (W + 2 * padding - (kW-1)*dilation - 1) div stride + 1;
{$if defined(USE_NAIVE)}
  // Naive implementation with threadings (fallback)
  for b := 0 to batch-1 do
    {$ifdef USE_MULTITHREADING}
    mp.&For(kernel, 0,  out_ch*outH);
    {$else}
    for i:= 0 to out_ch*outH-1 do
      kernel(i, nil);
    {$endif}
      //for oc := 0 to out_ch-1 do
      //    for oh := 0 to outH-1 do
              //for ow := 0 to outW-1 do begin
              //    if assigned(bias) then sum := bias[oc] else sum := 0.0;
              //    for ic := 0 to in_ch-1 do
              //        for kernel_row := 0 to kH-1 do
              //            for kernel_col := 0 to KW-1 do begin
              //                ih := oh * stride - padding + kernel_row;
              //                iw := ow * stride - padding + kernel_col;
              //
              //                if (ih >= 0) and (ih < H) and (iw >= 0) and (iw < W) then begin
              //                    in_idx := b * in_ch * H * W + ic * H * W + ih * W + iw;
              //                    w_idx  := oc * in_ch * kH * kW + ic * kH * kW + kernel_row * kW + kernel_col;
              //                    sum := sum + src[in_idx] * weights[w_idx];
              //                end;
              //            end;
              //
              //    out_idx := b * out_ch * outH * outW + oc * outH * outW + oh * outW + ow;
              //    dst[out_idx] := sum;
              //end;
  exit;
{$else}
    assert ((outH > 0) and (outW > 0), '[Conv2d] Invalid argments');
    outSpatial := outH*outW;
    col_size := in_ch * kH * kW * outH * outW;

    tile_rows := outH;
    {$if not defined(USE_IM2COL)}
    if col_size > MAX_COL_SIZE then
        begin
            row_size := in_ch * kH * kW * outW;
            tile_rows := MAX_COL_SIZE div row_size;
            if tile_rows < 1 then
                tile_rows := 1
        end;
    //tile_col_size := in_ch * kH * kW * tile_rows * outW;
    {$else}
    {$endif}
    if (KH*KW<>1) or ((stride<>1) or (padding<>0) or (tile_rows<>outH)) then
       col := TMemoryBlock.Create([in_ch, kH, kW, tile_rows, outW], 'IM2COL '+ TGUID.NewGuid.ToString());
      //col2 := TMemoryBlock.Create([in_ch, kH, kW, tile_rows, outW]);

    for b := 0 to batch -1 do  begin
        in_b := src + b * in_ch * H * W;
        out_b := dst + b * out_ch * outH * outW;
        tile_start := 0;
        while tile_start < outH do begin
          tile_end := tile_start+tile_rows;
          if tile_end > outH then
              tile_end := outH;
          tile_h := tile_end-tile_start;
          tile_pixels := tile_h * outW;
          col_row := 0;
          {$if defined(USE_IM2COL)}
          if (KH*KW=1) and (stride=1) and (padding=0) and (tile_rows=outH) then
            col.assignPtr(in_b, [in_ch, kH, kW, tile_rows, outW])   // zero-copy view (original shortcut)
          else
            QNNIm2Col(in_ch, H, W, KH, KW, padding, padding, stride, stride, 1, 1, in_b, col);
          {$else}
          if (KH*KW=1) and (stride=1) and (padding=0) and (tile_rows=outH) then
            col.assignPtr(in_b, [in_ch, kH, kW, tile_rows, outW])   // zero-copy view (original shortcut)
          else
            for ic := 0 to in_ch -1 do
              for kernel_row := 0 to kH -1 do
                for kernel_col := 0 to kW -1 do begin
                  for oh := tile_start to tile_end -1 do begin
                    ih := oh * stride + kernel_row - padding;
                    //col_idx := col_row * tile_pixels+(oh-tile_start) * outW;
                    ih := oh * stride + kernel_row*dilation - padding;
                    col_ptr := col + (col_row * tile_pixels+(oh-tile_start) * outW);
                    if (longword(ih) < longword(H)) then begin
                        FillChar(col_ptr[0], outW*sizeof(Single), #0);
                        input_col := kernel_col*dilation - padding;
                        first := 0;
                        if input_col < 0 then
                            first := (-input_col + stride - 1) div stride;
                        if (W-1 >= input_col) then
                            last := min(outW-1, (W-1-input_col) div stride)
                        else
                            last := -1;
                        if (last >= first) then
                            QNNCopyStrided(col_ptr + first, 1, in_b + ic*H*W + ih*W + first*stride + input_col, stride, last-first+1);  // [NEW] one path for all stride/dilation; move internally when stride=1
                    end else                                            // [DEL] replaced: old stride=1 clamped-move fast path AND the per-element ow loop (with its commented references)
                        FillChar(col_ptr[0], outW*sizeof(Single), #0);
                  end;
                  inc(col_row)
                end;
          {$endif}
          //QNNIm2Col(in_ch, H, W, KH, KW, padding, padding, stride, stride, 1, 1, in_b, col2);
          //col.printCompare(col2);
          K := in_ch * kH * kW;
          out_tile := out_b+tile_start * outW;
          cblas_gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, out_ch, tile_pixels, K, 1.0, weights, K, col, tile_pixels, 0.0, out_tile, outH * outW);
          inc(tile_start, tile_rows)
        end;
        if assigned(bias) then
          for oc := 0 to out_ch -1 do begin
            b_val := bias[oc];
            QNNBiasInplace(out_b + oc*outSpatial, b_val, outSpatial);
            //out_ch_ptr := out_b + oc*outH*outW;
            //for i := 0 to outSpatial -1 do
            //    out_ch_ptr[i] := out_ch_ptr[i] + b_val
          end
    end;
    col.free;
    //col2.free;
{$endif}
end;

class procedure TQNNSingleOPS.QNNNorm(const N: longint; const dst,
  src: PSingle; const weights: PSingle; const stride: longint;
  const isPopulation: boolean);
var
  mean, invStdDev: Single;
  i:longint;
begin
  mean := QNNMean(N, src, stride);
  invStdDev := 1/sqrt(QNNVariance(N, src, mean, stride, isPopulation) + EPSILON);
  if assigned(weights) then
    if stride=1 then
      QNNFusedBiasMulScale(dst, src, weights, -mean, invStdDev, N)
      //for i:=0 to N-1 do
      //  dst[i] := (src[i]-mean)*invStdDev*weights[i]
    else
      for i:=0 to N-1 do
        dst[i*stride] := (src[i*stride]-mean)*invStdDev*weights[i*stride]
  else
    if stride=1 then
      QNNFusedBiasScale(dst, src, -mean, invStdDev, N)
      //for i:=0 to N-1 do
      //  dst[i] := (src[i]-mean)*invStdDev
    else
      for i:=0 to N-1 do
        dst[i*stride] := (src[i*stride]-mean)*invStdDev
end;

class procedure TQNNSingleOPS.QNNNormRows(const dst, src, weights: PSingle;
  const rows, dim: integer; const isPopulation: boolean);
var r: longint;
begin
  for r :=0 to rows-1 do
      QNNNorm(dim, dst + r*dim, src + r*dim, weights, 1, isPopulation);
end;

class procedure TQNNSingleOPS.QNNMeansVars(const src, means, vars: PSingle;
  const rows, dim: integer; const batch: integer; const isPopulation: boolean);
var
  b, r, idx : longint;
  s, v : single;
begin
  for r:=0 to rows-1 do begin
    s := 0;
    for b:=0 to batch-1 do begin
      s := s + QNNSum(dim, src + (b*rows + r)*dim, 1);
    end;
    s := s / (batch*dim);
    means[r] := s;

    v := 0;
    for b:=0 to batch-1 do begin
      v := v + QNNVariance(dim, src + (b*rows + r)*dim, s, 1, isPopulation);
    end;
    vars[r] := v;
  end;
end;

class procedure TQNNSingleOPS.QNNRMSNorm(const N: longint; const dst, src: PSingle; const weights: PSingle; const stride: longint);
var
  invRMS, sum_sq, rms: single;
  i:longint;
begin
  //sum_sq := 0.0;
  //for i := 0 to N-1 do
  //  sum_sq := sum_sq + src[i]*src[i];
  //rms := sqrt(sum_sq / N + EPSILON);
  //invRMS := 1.0 / rms;
  //for i := 0 to N-1 do
  //    dst[i] := src[i]*invRMS*weights[i];
  invRMS := 1.0/sqrt(QNNSumSqr(N, src, stride)/N + EPSILON);
  if assigned(weights) then
    if stride =1 then
      QNNFusedMulScale(dst, src, weights, invRMS, N)
    else
      for i:= 0 to N-1 do
        dst[i*stride] := src[i*stride]*weights[i]*invRMS
  else
    if stride=1 then
      QNNScale(dst, src, invRMS, N)
    else
      for i:= 0 to N-1 do
        dst[i*stride] := src[i*stride]*invRMS

end;

class procedure TQNNSingleOPS.QNNRMSNormRows(const dst, src, weights: PSingle; const rows, dim: integer);
var
   r
   //, i
   : integer;
   //sq_sum, rms, rms_inv:Single;
   //x_row, out_row : PSingle;
begin
  // todo RMS_NORM Simdify
  for r :=0 to rows-1 do
      QNNRMSNorm(dim, dst + r*dim, src + r*dim, weights, 1);

end;

class procedure TQNNSingleOPS.QNNTanh(const dst, src: PSingle; const N: longint);
var
  i: Integer;
begin
  for i:=0 to N-1 do
    dst[i] := tanh(src[i])
end;

class procedure TQNNSingleOPS.QNNTanhInplace(const dst: PSingle; const N: longint);
var
  i: Integer;
begin
  for i:=0 to N-1 do
    dst[i] := tanh(dst[i])
end;

class procedure TQNNSingleOPS.QNNQKRMSNorm(const Q, K, QWeights, KWeights: PSingle; const seq, heads, headDim: longint);
var
  qh, kh : PSingle;
  rmsInv:Single;
  i, j, d:longint;
begin
{
  for i := 0 to seq-1 do begin
      for j := 0 to heads-1 do begin
          (* Q normalization *)
          qh := Q + i*heads*headDim + j*headDim;

          //float sum_sq = 0.0f;
          //for (int d = 0; d < head_dim; d++) begin
          //    sum_sq += qh[d] * qh[d];
          //end

          //rmsInv := 1.0 / sqrtf(sum_sq / head_dim + eps);
          //for (int d = 0; d < head_dim; d++) begin
          //    qh[d] = qh[d] * rms_inv * q_weight[d];
          //end
          QNNRMSNorm(headDim, qh, qh, QWeights);

          (* K normalization *)
          kh := K + i*heads*headDim + j*headDim;
          //sum_sq = 0.0f;
          //for (int d = 0; d < head_dim; d++) begin
          //    sum_sq += kh[d] * kh[d];
          //end
          //rms_inv = 1.0f / sqrtf(sum_sq / head_dim + eps);
          //for (int d = 0; d < head_dim; d++) begin
          //    kh[d] = kh[d] * rms_inv * k_weight[d];
          //end
          QNNRMSNorm(headDim, kh, kh, KWeights);

      end
  end
}
  QNNNormRows(Q, Q, QWeights, seq*heads, headDim);
  QNNNormRows(K, K, KWeights, seq*heads, headDim);

end;

class procedure TQNNSingleOPS.QNNRMSNormSeq(const dst, normWeights: PSingle; const seq, heads, headDim: longint);
var
  s:longint;
  head : PSingle;
begin
  //for s:= 0 to seq-1 do begin
  //  head := dst + s*heads*headDim;
  //  QNNRMSNormRows(head, head, normWeights, heads, headDim);
  //end;
  QNNNormRows(dst, dst, normWeights, seq*heads, headDim);
end;

//src,dst dimensions = [batch, num_groups, channels_per_group, h, w]
//                           ^ ---------- channels ----------^
//gamma, beta dimensions = [num_groups, channel_per_group]
class procedure TQNNSingleOPS.QNNGroupNorm(const dst, src, gamma, beta : PSingle; const batch, channels, H, W, num_groups:integer);
var
  channels_per_group, spatial, b, g
  , count
  , c_start, c_end
  , c, idx, i: integer;
  mean, diff, variance, std_inv, norm : Single;
  src1, dst1 : PSingle;
begin
    channels_per_group := channels div num_groups;
    spatial := H * W;
    // todo group norm simdify
    for b := 0 to batch-1 do begin
        for g := 0 to num_groups-1 do begin
            //c_start := g * channels_per_group;
            //c_end := c_start + channels_per_group;

            //mean := 0.0;
            //count := 0;
            //for c := c_start to c_end-1 do begin
            //    for i := 0 to spatial-1 do begin
            //        idx := b*channels*spatial + c*spatial + i;
            //        mean := mean + src[idx];
            //        inc(count);
            //    end
            //end;
            //mean := mean/count;


            //variance := 0.0;
            //for c := c_start to c_end-1 do begin
            //    for i := 0 to spatial-1 do begin
            //        idx := b*channels*spatial + c*spatial + i;
            //        diff := src[idx] - mean;
            //        variance := variance + diff*diff;
            //    end
            //end;
            //variance := variance / count;

            c_start := g * channels_per_group;
            src1 := src + b*channels*spatial + c_start*spatial;
            dst1 := dst + b*channels*spatial + c_start*spatial;
            mean :=QNNMean(channels_per_group*spatial, src1, 1);
            variance := QNNVariance(channels_per_group*spatial, src1, mean);

            std_inv := 1.0 / sqrt(variance + EPSILON);

            for c:= 0 to channels_per_group-1 do
              QNNFusedScaleBias(dst1 + c*spatial, src1 + c*spatial, gamma[c_start + c]*std_inv, beta[c_start + c] - mean*gamma[c_start + c]*std_inv, spatial);

            //for c := c_start to c_end-1 do begin
            //  for i := 0 to spatial-1 do begin
            //    idx := b*channels*spatial + c * spatial + i;
            //    dst[idx] := (src[idx] - mean)*std_inv*gamma[c] + beta[c];
            //  end
            //end
        end
    end
end;

class procedure TQNNSingleOPS.QNNBatchNorm(const dst, src,
                     running_mean, running_var, gamma, beta : PSingle;
                     const batch, channels, H, W: integer);
var
  spatial, c, n, i, idx : integer;
  mean, variance, std_inv, g, b_val:Single;
  src1, dst1 : PSingle;
begin
  // todo BatchNorm simdify
    spatial := H * W;
    for c := 0 to channels-1 do begin
        mean     := running_mean[c];
        variance := running_var[c];
        std_inv  := 1.0 / sqrt(variance + EPSILON);
        if assigned(gamma) then g :=  gamma[c] else g := 1.0;
        if assigned(beta) then b_val := beta[c] else b_val := 0.0;

        for n := 0 to batch-1 do begin
            src1:= src + n*channels*spatial + c*spatial;
            dst1:= dst + n*channels*spatial + c*spatial;
            QNNFusedScaleBias(dst1, src1, g*std_inv, b_val-mean*g*std_inv, spatial);
        end

        //for n := 0 to batch-1 do begin
        //    for i := 0 to spatial-1 do begin
        //        idx := n * channels * spatial + c * spatial + i;
        //        dst[idx] := g * (src[idx] - mean) * std_inv + b_val;
        //    end
        //end

    end
end;

class procedure TQNNSingleOPS.QNNSigmoidInplace(const x: PSingle;
  const N: integer);
var i:integer;
begin
  // todo sigmoid inplace simdify
  {$if defined(CPUX64) and defined(USE_AVX2)}
  sSiLU_avx2(N, x, nil, x, nil);
  {$else}
  for i := 0 to N-1 do
    x[i] := single(1.0) / (single(1.0) + fast_exp(-x[i]));
  {$endif}
end;

class procedure TQNNSingleOPS.QNNSigmoid(const dst, src: PSingle; const N: integer);
var i:integer;
begin
  // todo sigmoid simdify
  {$if defined(CPUX64) and defined(USE_AVX2)}
  sSiLU_avx2(N, src, nil, dst, nil);
  {$else}
  for i := 0 to N-1 do
    dst[i] := single(1.0) / (single(1.0) + fast_exp(-src[i]));
  {$endif}
end;

class procedure TQNNSingleOPS.QNNSiluInplace(const x: PSingle; const N: integer);
var
  i:integer;
  val :Single;
begin
  // todo silu inplace simdify
  {$if defined(CPUX64) and defined(USE_AVX2)}
  sSiLU_avx2(N, x, nil, nil, x);
  {$else}
  for i := 0 to N-1 do begin
      val := x[i];
      x[i] := val / (single(1.0) + fast_exp(-val));
  end
  {$endif}
end;

class procedure TQNNSingleOPS.QNNSilu(const dst, src: PSingle; const N: integer);
var
  i:integer;
  val :Single;
begin
  // todo silu priority simdify
  {$if defined(CPUX64) and defined(USE_AVX2)}
  sSiLU_avx2(N, src, nil, nil, dst);
  {$else}
    for i := 0 to N-1 do begin
        val := src[i];
        dst[i] := val / (single(1.0) + fast_exp(-val));
    end
  {$endif}
end;

class procedure TQNNSingleOPS.QNNSiluMul(const gate, up:PSingle; const N:integer);
var
  i: integer;
  val : Single;
begin

  // todo siluMul priority simdify
  {$if defined(CPUX64) and defined(_USE_AVX2)}
  sSiLU_avx2(N, gate, up, nil, gate);
  {$else}
  for i := 0 to N-1 do begin
    val := gate[i];
    //gate[i] := (val / (single(1.0) + fast_exp(-val))) * up[i];
    gate[i] := (val / (single(1.0) + exp(-val))) * up[i];
  end
  {$endif}
end;

class procedure TQNNSingleOPS.QNNSoftmax(const x: PSingle; const N: integer);
var
  i: longint;
  max_val, sum, inv_sum: Single;
  Q:array of single;
begin
//setlength(Q, N);
//move(X^, Q[0], N*sizeof(single));
//sSoftMax_avx2(N, pointer(Q));
{$if defined(CPUX64) and defined(USE_AVX2)}
  sSoftmax_avx2(N, x);
{$else}
  max_val := QNNMax(N, x);
  sum := 0.0;
  for i := 0 to N-1 do begin
      //x[i] := fast_exp(x[i]-max_val);
      x[i] := exp(x[i]-max_val);
      sum := sum + x[i]
  end;
  inv_sum := single(1.0) / sum;
  QNNScaleInplace(x, inv_sum, N);
{$endif}
//printCompare(N, x, pointer(Q));
end;

//procedure softmax(const N: longint ;const a:TArray<single>; const offset:longint);
//var
//  i: longint;
//  max_val, sum, inv_sum: Single;
//begin
//  // todo softmax simdify
//  //max_val := x[0];
//  //for i := 1 to N -1 do
//  //    if x[i] > max_val then
//  //        max_val := x[i];
//  max_val := TQNNSingleOps.QNNMax(N, PSingle(a)+offset);
//  sum := 0.0;
//  for i := 0 to N-1 do begin
//      //x[i] := fast_exp(x[i]-max_val);
//      a[i+offset] := exp(a[i+offset]-max_val);
//      sum := sum + a[i+offset]
//  end;
//  inv_sum := single(1.0) / sum;
//  for i := 0 to N-1 do
//      a[i+offset] := a[i+offset] * inv_sum
//end;

class procedure TQNNSingleOPS.QNNSoftmaxRows(const x: PSingle; const rows, cols: integer);
var
    i: longint;
    //c : longint;
    //row: PSingle;
    //max_val, sum, inv_sum: Single;
    ////a : TArray<single>;

{$ifdef FPC}
procedure worker(idx:IntPtr; data:pointer);
{$else}
   worker:TThreadProcNested;
begin
  worker := procedure (idx:IntPtr; data:pointer)
{$endif}
begin
  QNNSoftmax(x + idx*cols, cols);
end;
{$ifdef FPC}
begin
{$endif}
  //Pointer(a) := X;
  // todo softmax simdify
{$ifdef USE_MULTITHREADING}
    mp.&For(worker, 0, rows);
{$else}
    for i := 0 to rows -1 do
      //softmax(cols, TArray<Single>(x), i*cols);
      QNNSoftmax(x + i*cols, cols);
{$endif}
      //begin
      //  row := x+ i*cols;
      //  max_val := row[0];
      //  for c := 1 to cols -1 do
      //      if row[c] > max_val then
      //          max_val := row[c];
      //  sum := 0.0;
      //  for c := 0 to cols -1 do
      //      begin
      //          row[c] := fast_exp(row[c]-max_val);
      //          sum := sum + row[c]
      //      end;
      //  inv_sum := 1.0 / sum;
      //  for c := 0 to cols -1 do
      //      row[c] := row[c] * inv_sum
      //end
end;

(* ========================================================================
 * Attention Operations
 * ======================================================================== *)

(* SDPA (Scaled dot-product attention): softmax(Q @ K^T / sqrt(d)) @ V.
 * This is the naive implementation that materializes the full seq_q x seq_k
 * attention matrix. Used only for small sequences; the transformer's main
 * attention path uses flash_attention() or the GPU kernel instead. *)
class procedure TQNNSingleOPS.QNNAttention(const dst, Q, K, V: PSingle;
  const batch, heads, seq_q, seq_k, head_dim: longint; scale: Single);
var
    scores, qq, kk, vv, o: PSingle;
    b, h, i, j, d: longint;
    dot, sum: Single;
begin
  //todo QNNAttention SIMDIFY
    if length(workspace) < seq_q*seq_k then
      setlength(workspace, seq_q*seq_k);
    scores := pointer(workspace);
    if scale = 0 then scale := 1/sqrt(head_dim);
    for b := 0 to batch -1 do
        for h := 0 to heads -1 do
            begin
                qq := Q +(b*seq_q*heads + h) * head_dim;
                kk := K +(b*seq_k*heads + h) * head_dim;
                vv := V +(b*seq_k*heads + h) * head_dim;
                o := dst+(b*seq_q*heads + h) * head_dim;
                {$if 1=1}
                cblas_gemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                          seq_q, seq_k, head_dim,
                                          scale,  qq, heads*head_dim,
                                          kk, heads*head_dim,
                                          0, scores, seq_k);
                //if scale<>1 then QNNScale(scores, scores, scale, seq_q*seq_k);
                {$else}
                for i := 0 to seq_q -1 do
                    for j := 0 to seq_k -1 do
                        begin
                            dot := 0.0;
                            for d := 0 to head_dim -1 do
                                dot := dot + (qq[i*heads*head_dim+d] * kk[j*heads*head_dim+d]);
                            scores[i * seq_k+j] := dot * scale
                        end;
                {$endif}
                QNNSoftmaxRows(scores, seq_q, seq_k);
                {$if 1=1}
                cblas_gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                          seq_q, head_dim, seq_k,
                                          1, scores, seq_k,
                                          vv, heads*head_dim,
                                          0, o, heads*head_dim);
                {$else}
                for i := 0 to seq_q -1 do
                    for d := 0 to head_dim -1 do
                        begin
                            sum := 0.0;
                            for j := 0 to seq_k -1 do
                                sum := sum + (scores[i*seq_k + j] * vv[j*heads*head_dim + d]);
                            o[i * heads*head_dim+d] := sum
                        end
                {$endif}
            end;
end;

(* ========================================================================
 * Flash Attention - Memory-Efficient Tiled Attention
 *
 * Uses online softmax algorithm to compute attention without materializing
 * the full [seq_q, seq_k] attention matrix. Reduces memory from O(n�) to O(n).
 *
 * Algorithm (for each query position):
 * 1. Initialize: max_score = -inf, sum = 0, output = 0
 * 2. For each key/value block:
 *    - Compute local scores = Q @ K^T * scale
 *    - Update running max and sum with correction factors
 *    - Accumulate weighted values into output
 * 3. Normalize: output /= sum
 *
 * Reference: "FlashAttention: Fast and Memory-Efficient Exact Attention"
 * ======================================================================== *)

(*
 * Flash attention for a single head.
 * Q: [seq_q, head_dim], K: [seq_k, head_dim], V: [seq_k, head_dim]
 * out: [seq_q, head_dim]
 * Uses O(head_dim) working memory per query instead of O(seq_k).
 *)
class procedure TQNNSingleOPS.QNNFlashAttentionHead(const dst, Q, K,
  V: PSingle; const seq_q, seq_k, head_dim: longint; const scale: Single);
var
    i, d, j: longint;
    q_row, o_row, k_row, v_row: PSingle;
    max_score, sum_exp, score, correction, weight, inv_sum: Single;
begin
    // todo FlashAttentionHead simdify
    for i := 0 to seq_q -1 do
        begin
            q_row := Q   + i*head_dim;
            o_row := dst + i*head_dim;
            max_score := 0.0;
            sum_exp := 0.0;
            QNNFill(o_row, 0, head_dim);
            //for d := 0 to head_dim -1 do
            //    o_row[d] := 0.0;
            for j := 0 to seq_k -1 do
                begin
                    k_row := K+j * head_dim;
                    v_row := V+j * head_dim;
                    //score := 0.0;
                    //for d := 0 to head_dim -1 do
                    //    score := score + (q_row[d] * k_row[d]);
                    //score := score * scale;
                    score := scale*QNNDot(q_row, k_row, head_dim);
                    if score > max_score then
                        begin
                            correction := fast_exp(max_score-score);
                            //correction := exp(max_score-score);
                            sum_exp := sum_exp*correction + 1.0;
                            QNNFusedScaleAdd(o_row, o_row, v_row, correction, head_dim);
                            //for d := 0 to head_dim -1 do
                            //    o_row[d] := o_row[d]*correction + v_row[d];
                            max_score := score
                        end
                    else
                        begin
                            weight := fast_exp(score-max_score);
                            //weight := exp(score-max_score);
                            sum_exp := sum_exp + weight;
                            cblas_axpy(head_dim, weight, v_row, 1, o_row, 1);
                            //for d := 0 to head_dim -1 do
                            //    o_row[d] := o_row[d] + (weight * v_row[d])
                        end
                end;
            if sum_exp > 0 then begin
              inv_sum := single(1.0) / sum_exp;
              cblas_scal(head_dim, inv_sum, o_row, 1);
            end;
            //for d := 0 to head_dim -1 do
            //    o_row[d] := o_row[d] * inv_sum
        end
end;

(*
 * Flash attention with BLAS-optimized tiling.
 * Processes queries in tiles for better cache utilization.
 * Uses BLAS for tile-level matrix operations when available.
 *
 * Q: [seq_q, head_dim], K: [seq_k, head_dim], V: [seq_k, head_dim]
 * out: [seq_q, head_dim]
 * tile_scores: scratch buffer of size [q_tile_size, k_tile_size]
 *)
class procedure TQNNSingleOPS.QNNFlashAttentionHeadTiled(const dst, Q, K, V: PSingle; const seq_q, seq_k, head_dim: longint;
                     const scale: Single; const tile_scores: PSingle; const q_tile_size, k_tile_size: longint);
var
    max_scores, sum_exps, Q_tile, K_tile, V_tile, score_row, o_row, out_tile, v_row: PSingle;
    i, k_start, k_end, k_len, q_start, q_end, q_len, qi, ki, d: longint;
    tile_max, old_max, new_max, correction, weight, inv_sum: Single;
begin
  // todo FlashAttentionHeadTiled simdify
  // cache frendly flash attention head
    if length(workspace)< 2*seq_q then setLength(workspace, 2*seq_q);
    max_scores := pointer(workspace);
    sum_exps := @workspace[seq_q];

    //for i := 0 to seq_q -1 do
    //    begin
    //        max_scores[i] := -1;
    //        sum_exps[i] := 0.0
    //    end;

    QNNFill(max_scores, -1, seq_q);
    QNNFill(sum_exps,  0.0, seq_q);


    //fillchar(dst^, seq_q*head_dim*sizeof(Single), 0);
    QNNFill(dst, 0, seq_q*head_dim);
    k_start := 0;
    while k_start < seq_k do begin
        if (k_start+k_tile_size < seq_k) then
            k_end := k_start+k_tile_size
        else
            k_end := seq_k;
        k_len := k_end-k_start;
        q_start := 0;
        while q_start < seq_q do begin
            if (q_start+q_tile_size < seq_q) then
                q_end := q_start+q_tile_size
            else
                q_end := seq_q;
            q_len := q_end-q_start;
            Q_tile := Q+q_start * head_dim;
            K_tile := K+k_start * head_dim;
            V_tile := V+k_start * head_dim;
            out_tile := dst+q_start * head_dim;
            cblas_gemm(CblasRowMajor, CblasNoTrans, CblasTrans, q_len, k_len, head_dim, scale, Q_tile, head_dim, K_tile, head_dim, 0.0, tile_scores, k_tile_size);
            for qi := 0 to q_len -1 do begin
                i := q_start+qi;
                score_row := tile_scores+qi * k_tile_size;
                o_row := out_tile+qi * head_dim;
                tile_max := QNNMax(k_len, score_row);
                //tile_max := score_row[0];
                //for ki := 1 to k_len -1 do
                //    if score_row[ki] > tile_max then
                //        tile_max := score_row[ki];
                old_max := max_scores[i];
                if (tile_max > old_max) then
                    new_max := tile_max
                else
                    new_max := old_max;
                //if old_max > -1 then begin
                if (sum_exps[i] > 0) and (new_max <> old_max) then begin
                    correction := fast_exp(old_max-new_max);
                    //correction := exp(old_max-new_max);
                    sum_exps[i] := sum_exps[i] * correction;
                    cblas_scal(head_dim, correction, o_row, 1);
                    //for d := 0 to head_dim -1 do
                    //    o_row[d] := o_row[d] * correction
                end;
                for ki := 0 to k_len -1 do  begin
                    weight := fast_exp(score_row[ki]-new_max);
                    //weight := exp(score_row[ki]-new_max);
                    sum_exps[i] := sum_exps[i] + weight;
                    v_row := V_tile+ki * head_dim;
                    cblas_axpy(head_dim, weight, v_row, 1, o_row, 1);
                    //for d := 0 to head_dim -1 do
                    //    o_row[d] := o_row[d] + (weight * v_row[d])
                end;
                max_scores[i] := new_max
            end;
            inc(q_start, q_tile_size)
        end;
        k_start := k_start + k_tile_size
    end;
    for i := 0 to seq_q -1 do  begin
         if sum_exps[i] > 0 then
           cblas_scal(head_dim, single(1.0)/sum_exps[i], dst+i*head_dim, 1);
        //inv_sum := 1.0 / sum_exps[i];
        //o_row := dst+i * head_dim;
        //for d := 0 to head_dim -1 do
        //    o_row[d] := o_row[d] * inv_sum
    end;
end;

(*
 * Flash attention for multi-head attention.
 * Works on [seq, heads*head_dim] layout (same as transformer tensors).
 *
 * Q: [seq_q, heads * head_dim]
 * K: [seq_k, heads * head_dim]
 * V: [seq_k, heads * head_dim]
 * out: [seq_q, heads * head_dim]
 *
 * Memory usage: O(seq_q + tile_size�) instead of O(seq_q * seq_k)
 *)
class procedure TQNNSingleOPS.QNNFlashAttention(const dst, Q, K, V: PSingle;
  const batch, heads, seq_q, seq_k, head_dim: longint; scale: Single);
const
    q_tile_size = 32;
    k_tile_size = 64;
var
    h, i, d, j, hidden, off: longint;
    Q_head, K_head, V_head, out_head, Q_contig, K_contig, V_contig, out_contig: PSingle;
    tile_scores : array[0..q_tile_size * k_tile_size-1] of Single;

    //scores : PSingle;
begin
  if scale =0 then scale := 1/sqrt(head_dim);

(*
  scores := pointer(workspace);
  for i := 0 to heads-1 do begin
      //qh := Q      + i*head_dim;
      //kh := K      + i*head_dim;
      //vh := V      + i*head_dim;
      //oh := dst    + i*head_dim;
      //sh := scores + i*seq_q*seq_k;

      cblas_gemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  seq_q, seq_k, head_dim,
                  scale,
                  Q      + i*head_dim, hidden,
                  K      + i*head_dim, hidden,
                  0.0,
                  scores + i*seq_q*seq_k, seq_k);
      QNNSoftmax(scores + i*seq_q*seq_k, seq_q, seq_k);

      cblas_gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  seq_k, head_dim, seq_q,
                  1.0,
                  scores + i*seq_q*seq_k, seq_k,
                  V      + i*head_dim, hidden,
                  0.0,
                  dst    + i*head_dim, hidden);
  end;
  exit;
*)
  //tile_scores := PSingle(malloc(q_tile_size * k_tile_size * sizeof(float)));
  hidden := heads * head_dim;
  if scale = 0 then scale := 1/sqrt(head_dim);

  //if length(workspace) < 2*head_dim*(seq_k+seq_q) then
  //    setLength(workspace, 2*head_dim*(seq_k+seq_q));
  if length(workspace) < 2*head_dim*(seq_k+seq_q) + 2*seq_q then
      setLength(workspace, 2*head_dim*(seq_k+seq_q) + 2*seq_q);

  off := 2*seq_q;   // [0..2*seq_q) is reserved for QNNFlashAttentionHeadTiled's max_scores/sum_exps
  Q_contig   := @workspace[off]; inc(off, seq_q*head_dim);
  K_contig   := @workspace[off]; inc(off, seq_k*head_dim);
  V_contig   := @workspace[off]; inc(off, seq_k*head_dim);
  out_contig := @workspace[off];

  for h := 0 to heads -1 do begin
    Q_head := Q+h * head_dim;
    K_head := K+h * head_dim;
    V_head := V+h * head_dim;
    out_head := dst + h*head_dim;
    if (seq_q <= 64) and (seq_k <= 128) then begin
      for i := 0 to seq_q -1 do
          QNNCopy(Q_contig+i*head_dim, Q_head+i*hidden, head_dim);
          //for d := 0 to head_dim -1 do
          //    Q_contig[i * head_dim+d] := Q_head[i * hidden+d];
      for j := 0 to seq_k -1 do begin
          QNNCopy(K_contig+j*head_dim, K_head+j*hidden{heads*head_dim}, head_dim);
          QNNCopy(V_contig+j*head_dim, V_head+j*hidden{heads*head_dim}, head_dim);
          //for d := 0 to head_dim -1 do
          //    begin
          //        K_contig[j * head_dim+d] := K_head[j * hidden+d];
          //        V_contig[j * head_dim+d] := V_head[j * hidden+d]
          //    end;
      end;
      QNNFlashAttentionHead(out_contig, Q_contig, K_contig, V_contig, seq_q, seq_k, head_dim, scale);
      for i := 0 to seq_q -1 do
          QNNCopy(out_head+i*hidden, out_contig+i*head_dim, head_dim);
          //for d := 0 to head_dim -1 do
          //    out_head[i * hidden+d] := out_contig[i * head_dim+d];
    end else begin
      for i := 0 to seq_q -1 do
          QNNCopy(Q_contig+i*head_dim, Q_head+i*hidden, head_dim);
          //for d := 0 to head_dim -1 do
          //    Q_contig[i * head_dim+d] := Q_head[i * hidden+d];
      for j := 0 to seq_k -1 do begin
          QNNCopy(K_contig+j*head_dim, K_head+j*hidden{heads*head_dim}, head_dim);
          QNNCopy(V_contig+j*head_dim, V_head+j*hidden{heads*head_dim}, head_dim);
          //for d := 0 to head_dim -1 do
          //    begin
          //        K_contig[j * head_dim+d] := K_head[j * hidden+d];
          //        V_contig[j * head_dim+d] := V_head[j * hidden+d]
          //    end;
      end;
      QNNFlashAttentionHeadTiled(out_contig, Q_contig, K_contig, V_contig, seq_q, seq_k, head_dim, scale, @tile_scores[0], q_tile_size, k_tile_size);

      for i := 0 to seq_q -1 do
          QNNCopy(out_head+i*hidden, out_contig+i*head_dim, head_dim);
          //for d := 0 to head_dim -1 do
          //    out_head[i * hidden+d] := out_contig[i * head_dim+d];
    end
  end;
end;

//RoPE (Rotary Position Embeddings)
{
class procedure TQNNSingleOPS.QNNComputeRoPE2(const dst: PSingle; const maxSeq,
  dim: longint; const theta: Single);
var
  pos, i, halfdim, d:longint;
  freq, angle:Single;
begin
  halfdim := dim div 2;
  for pos := 0 to maxSeq-1 do begin
      d := pos*dim;
      for i :=0 to halfdim-1 do begin
          freq  := 1.0 / power(theta, (2*i)/dim);
          angle := pos*freq;
          inc(d, 2);
          dst[d]     := cos(angle);
          dst[d + 1] := Sin(angle);
      end;
  end;
end;
}
// stride must be is either 1 or 2
class procedure TQNNSingleOPS.QNNComputeRoPE(const cosOut, sinOut: PSingle;
  const maxSeqLen, headDim: longint; const theta: Single; const stride: longint);
var
  half_dim, pos, i, start:longint;
  freq, angle : Single;
begin
  assert(cosOut<>sinOut,'ERROR QNNComputeRoPE : outputs cannot be the same for sinOut and cosOut');
  half_dim := headDim div 2;
  for pos := 0 to maxSeqLen-1 do begin
    start := pos * half_dim;
    for i := 0 to half_dim-1 do begin
        freq  := 1.0 / power(theta, (2*i) / headDim);
        angle := pos * freq;
        cosOut[start + i*stride] := cos(angle);
        sinOut[start + i*stride] := sin(angle);
    end
  end;
end;

{
class procedure TQNNSingleOPS.QNNComputeRoPE2D(const cosDst, sinDst: PSingle;
  const patch_h, patch_w, dim: longint; const theta: Single;
  const offset_t: longint);
var
  d, hy, wx, pos, halfdim:longint;
  cos_p, sin_p : PSingle;
  angle_h, angle_w, cos_h, cos_w, sin_h, sin_w: Single;
  freqs: array[0..15] of Single;
begin
  halfdim := dim div 2;  (* 16 dims per half-axis *)
  //int seq = patch_h * patch_w;
  //(void)seq;

  (* Precompute base frequencies on stack (axis_dim is always 32, half_axis=16) *)
  for d:= 0 to halfdim-1 do
    freqs[d] := 1 / power(theta, (2*d) / dim);

  for hy := 0 to patch_h-1 do begin
    for wx := 0 to patch_w-1 do begin
      pos := hy * patch_w + wx;
      cos_p := cosDst + pos*dim*4;  (* 4 axes * 32 dims each = 128 *)
      sin_p := sinDst + pos*dim*4;

      (* Axis 0 (dims 0-31): T position = 0, so cos=1, sin=0 *)
      for d := 0 to dim-1 do begin
        cos_p[d] := 1.0;
        sin_p[d] := 0.0;
      end;

      (* Axis 1 (dims 32-63): H position (y/height)
       * Python RoPE stacks [cos, -sin, sin, cos] as 2x2 matrix per freq.
       * For apply_rope: out = [[cos, -sin], [sin, cos]] @ [x0, x1]
       * We store cos/sin per pair and apply_rope_2d handles the rotation.
       *)
      for d := 0 to halfdim-1 do begin
          angle_h := hy * freqs[d];
          cos_h := cos(angle_h);
          sin_h := sin(angle_h);
          (* Each frequency contributes to a pair of dimensions *)
          pos := dim + d*2;
          cos_p[pos] := cos_h;
          cos_p[pos + 1] := cos_h;
          sin_p[pos] := sin_h;
          sin_p[pos + 1] := sin_h;
      end;

      (* Axis 2 (dims 64-95): W position (x/width) *)
      for d := 0 to halfdim-1 do begin
          angle_w := wx * freqs[d];
          cos_w := cos(angle_w);
          sin_w := sin(angle_w);
          pos := dim*2 + d*2;
          cos_p[pos] := cos_w;
          cos_p[pos + 1] := cos_w;
          sin_p[pos] := sin_w;
          sin_p[pos + 1] := sin_w;
      end;

      (* Axis 3 (dims 96-127): L position = 0, so cos=1, sin=0 *)
      for d := 0 to dim -1  do begin
          pos := dim*3 + d;
          cos_p[pos] := 1.0;
          sin_p[pos] := 0.0;
      end
    end
  end

end;
}
class procedure TQNNSingleOPS.QNNComputeRoPE2D(const cosDst, sinDst: PSingle;
  const patch_h, patch_w, dim: longint; const theta: Single;
  const offset_t: longint);
var
  d, hy, wx, pos, halfdim:longint;
  cos_p, sin_p : PSingle;
  angle_h, angle_w, angle_t, cos_h, cos_w, cos_t, sin_h, sin_w, sin_t: Single;
  freqs: array[0..15] of Single;
begin
  assert(dim<=32,'ERROR QNNComputeRoPE2D : [dim] is out of range');
  halfdim := dim div 2;  (* 16 dims per half-axis *)
  //int seq = patch_h * patch_w;
  //(void)seq;

  (* Precompute base frequencies on stack (axis_dim is always 32, half_axis=16) *)
  for d:= 0 to halfdim-1 do
    freqs[d] := 1 / power(theta, (2*d) / dim);

  for hy := 0 to patch_h-1 do begin
    for wx := 0 to patch_w-1 do begin
      pos := hy * patch_w + wx;
      cos_p := cosDst + pos*dim*4;  (* 4 axes * 32 dims each = 128 *)
      sin_p := sinDst + pos*dim*4;


      if offset_t=0 then
        (* Axis 0 (dims 0-31): T position = 0, so cos=1, sin=0 *)
        for d := 0 to dim-1 do begin
          cos_p[d] := 1.0;
          sin_p[d] := 0.0;
        end
      else
        (* Axis 0 (dims 0-31): T position = t_offset (non-zero for refs) *)
        for d := 0 to halfdim-1 do begin
            angle_t := offset_t * freqs[d];
            cos_t := cos(angle_t);
            sin_t := sin(angle_t);
            pos := d*2;
            cos_p[pos] := cos_t;
            cos_p[pos + 1] := cos_t;
            sin_p[pos] := sin_t;
            sin_p[pos + 1] := sin_t;
        end;

      for d := 0 to halfdim-1 do begin
          angle_h := hy * freqs[d];
          cos_h := cos(angle_h);
          sin_h := sin(angle_h);
          (* Each frequency contributes to a pair of dimensions *)
          pos := dim + d*2;
          cos_p[pos] := cos_h;
          cos_p[pos + 1] := cos_h;
          sin_p[pos] := sin_h;
          sin_p[pos + 1] := sin_h;
      end;

      (* Axis 2 (dims 64-95): W position (x/width) *)
      for d := 0 to halfdim-1 do begin
          angle_w := wx * freqs[d];
          cos_w := cos(angle_w);
          sin_w := sin(angle_w);
          pos := dim*2 + d*2;
          cos_p[pos] := cos_w;
          cos_p[pos + 1] := cos_w;
          sin_p[pos] := sin_w;
          sin_p[pos + 1] := sin_w;
      end;

      (* Axis 3 (dims 96-127): L position = 0, so cos=1, sin=0 *)
      for d := 0 to dim -1  do begin
          pos := dim*3 + d;
          cos_p[pos] := 1.0;
          sin_p[pos] := 0.0;
      end
    end
  end
end;


class procedure TQNNSingleOPS.QNNComputeRoPEText(const cosDst, sinDst: PSingle; const txt_seq, axis_dim: longint; const theta: Single);
var
  half_axis, head_dim, d, s, pos: longint;
  cos_p: PSingle;
  sin_p: PSingle;
  angle, cos_l, sin_l: Single;
  freqs : array[0..15]of Single;
begin
  assert(axis_dim<=32,'ERROR QNNComputeRoPEText : [head_dim] is out of range');
  half_axis := axis_dim div 2;
  head_dim := axis_dim * 4;
  for d := 0 to half_axis -1 do
    freqs[d] := 1.0 / power(theta, (2 * d) / axis_dim);
  for s := 0 to txt_seq -1 do
    begin
      cos_p := cosDst+s * head_dim;
      sin_p := sinDst+s * head_dim;
      for d := 0 to axis_dim * 3 -1 do
        begin
            cos_p[d] := 1.0;
            sin_p[d] := 0.0
        end;
      for d := 0 to half_axis -1 do
        begin
          angle := s * freqs[d];
          cos_l := cos(angle);
          sin_l := sin(angle);
          pos := axis_dim*3 + d*2;
          cos_p[pos]     := cos_l;
          cos_p[pos + 1] := cos_l;
          sin_p[pos]     := sin_l;
          sin_p[pos + 1] := sin_l
        end
    end
end;

(* Apply precomputed RoPE (Rotary Position Embedding) in-place using the
 * split-half convention: dim d pairs with dim d+half for rotation. This is
 * the Flux convention (4-axis, split-half); Z-Image uses consecutive pairs
 * via a separate kernel. RoPE lets the transformer learn relative position
 * from the dot-product structure of Q and K. *)
(*
class procedure TQNNSingleOPS.QNNApplyRoPE(const dst, freqs: PSingle; const batch, seq, heads,
  head_dim: longint);
var
    head: PSingle;
    half_dim, b, s, h, i: longint;
    cos_val, sin_val: Single;
    x0, x1: Single;
begin
    //todo QNNApply RoPE SIMDIFY
    half_dim := head_dim div 2;
    for b := 0 to batch -1 do
      for s := 0 to seq -1 do
        for h := 0 to heads -1 do begin
            head := dst+((b * seq+s) * heads+h) * head_dim;
            for i := 0 to half_dim -1 do begin
                cos_val := freqs[s*head_dim + i*2];
                sin_val := freqs[s*head_dim + i*2+1];
                x0 := head[i];
                x1 := head[i+half_dim];
                head[i]          := x0*cos_val - x1*sin_val;
                head[i+half_dim] := x0*sin_val + x1*cos_val
            end
        end
end;
*)

(*
class procedure TQNNSingleOPS.QNNApplyRoPE2(const dst, cosIn, sinIn: PSingle; const numHeads, headDim: longint);
var
  halfDim, h, i :longint;
  head : PSingle;
  x0, x1 : Single;
begin
  halfDim := headDim div 2;           // todo Priority SIMD
  for h:=0 to numHeads-1 do begin
    head := dst + h*headDim;
    for i:=0 to halfDim-1 do begin
      x0 := head[i];
      x1 := head[i+halfDim];
      head[i]           := x0*cosIn[i] - x1*sinIn[i];
      head[i + halfDim] := x0*sinIn[i] + x1*cosIn[i];
    end;
  end;
end;
*)

class procedure TQNNSingleOPS.QNNApplyRoPE(const dst, cosIn, sinIn: PSingle;
  const seqLen, numHeads, headDim: longint; const interleaved: boolean);
var
  halfDim, s, h, d, i, idx:longint;
  head : PSingle;
  x0, x1, cos_val, sin_val : single;
  stride: longint;
begin
  halfDim := headDim div 2;      // todo Priority SIMD
  if interleaved then stride := 1 else stride := halfDim;
  //for s := 0 to seqLen-1 do begin
  for i := 0 to seqLen*numHeads-1 do begin
    //s := i div numHeads;
    //h := i mod numHeads;
    DivMod(i, numHeads, s, h);
    idx := s*halfDim;
    //QNNApplyRope2(dst + s*numHeads*headDim, cosIn + s*halfDim, sinIn + s*halfDim, numHeads, headDim)
    //for h:=0 to numHeads-1 do begin
      head := dst + (s*numHeads + h)*headDim;

      for d:=0 to halfDim-1 do begin
        x0 := head[d];
        x1 := head[d + stride];
        cos_val := cosIn[idx + d];
        sin_val := sinIn[idx + d];;
        head[d]          := x0*cos_val - x1*sin_val;
        head[d + stride] := x0*sin_val + x1*cos_val;
      end;
    //end;
  end;
end;

{
class procedure TQNNSingleOPS.QNNApplyRoPEQK(const q, k, cosIn, sinIn: PSingle;
  const seq_len, num_q_heads, num_kv_heads, head_dim: longint);
var
  half_dim, s, i, h, pos : longint;
  x0, x1, cos_val, sin_val : double;
  q_head, k_head, cos_row, sin_row : PSingle;
begin
  //half_dim := head_dim div 2;

  (* Apply RoPE to Q *)
  //for s := 0 to seq_len-1 do begin
  //    pos := s * half_dim;
  //
  //    for h := 0 to num_q_heads-1 do begin
  //        q_head := Q + s * num_q_heads * head_dim + h * head_dim;
  //
  //        for i := 0 to half_dim-1 do begin
  //            x0 := q_head[i];
  //            x1 := q_head[i + half_dim];
  //            cos_val := cosIn[pos + i];
  //            sin_val := sinIn[pos + i];
  //            q_head[i]            := x0*cos_val - x1*sin_val;
  //            q_head[i + half_dim] := x0*sin_val + x1*cos_val;
  //        end;
  //    end;
  //end;
  QNNApplyRoPE(q, cosIn, sinIn, seq_len, num_q_heads, head_dim);

  (* Apply RoPE to K *)
  //for s := 0 to seq_len-1 do begin
  //    cos_row := cosIn + s * half_dim;
  //    sin_row := sinIn + s * half_dim;
  //
  //    for h := 0 to num_kv_heads-1 do begin
  //        k_head := K + s*num_kv_heads*head_dim + h*head_dim;
  //
  //        for i := 0 to half_dim-1 do begin
  //            x0 := k_head[i];
  //            x1 := k_head[i + half_dim];
  //            cos_val := cos_row[i];
  //            sin_val := sin_row[i];
  //
  //            k_head[i]            := x0*cos_val - x1*sin_val;
  //            k_head[i + half_dim] := x0*sin_val + x1*cos_val;
  //        end;
  //    end;
  //end;
  QNNApplyRoPE(k, cosIn, sinIn, seq_len, num_kv_heads, head_dim);

end;
}

class procedure TQNNSingleOPS.QNNApplyRoPE2D(const dst, cos_freq,
  sin_freq: PSingle; const seq, heads, head_dim: longint);
var s, d, h, idx, i, half_dim:longint;
  cos_s, sin_s, vec :PSingle;
  cos_val,sin_val, x0, x1 : Single;
begin
  half_dim := head_dim div 2;
  //axis_dim;  (* head_dim = 128 = 4 * axis_dim (axis_dim = 32) *)
  //for i := 0 to seq-1 do begin         // todo priority SIMD
  for i := 0 to seq*heads-1 do begin         // todo priority SIMD
    s := i div heads;
    h := i mod heads;
    cos_s := cos_freq + s*head_dim;  (* [128] *)
    sin_s := sin_freq + s*head_dim;

    //for h := 0 to heads-1 do begin
      vec := dst + (s*heads + h) * head_dim;
      (* Apply rotation to all 128 dims in pairs (0,1), (2,3), ... (126,127) *)
      for d := 0 to half_dim-1 do begin
        idx := d*2;
        cos_val := cos_s[idx];  (* cos[d] == cos[d+1] due to repeat_interleave *)
        sin_val := sin_s[idx];
        x0 := vec[idx];
        x1 := vec[idx + 1];
        (* Complex rotation: (x0 + i*x1) * (cos + i*sin) *)
        vec[idx  ] := x0*cos_val - x1*sin_val;
        vec[idx+1] := x0*sin_val + x1*cos_val;
      //end;
      //inc(d, 2)
    end
  end
end;

class function TQNNSingleOPS.QNNTimeStepEmbedding(const t: Single; const dim: integer; const max_period: Single): TMemoryBlock;
var
  half_dim, i : longint;
  log_max, freq, angle : Single;
  dst_ptr : PSingle;
begin
  half_dim := dim div 2;
  log_max := ln(max_period);
  result := TMemoryBlock.Create([2, half_dim], 'QNNTimeStepEmbedding' + TGUID.NewGuid.ToString());
  dst_ptr := result;
  for i := 0 to half_dim-1 do begin
      (* freq = exp(-log(max_period) * i / half_dim) *)
      freq := fast_exp(-log_max * (i / half_dim));
      //freq := exp(-log_max * (i / half_dim));
      angle := t * freq;
      dst_ptr[i] := cos(angle);           (* cos part first (flip_sin_to_cos=True) *)
      dst_ptr[i + half_dim] := sin(angle);    (* sin part second *)
  end
end;

class procedure TQNNSingleOPS.QNNMatTriangularFill(const dim: integer; const dst: PSingle; const val: Single; const mask: PLongint);
var r, c, w, h: longint;

begin
  //assert((dim>0) and (dim*dim<=dst.count) and (length(dst.shape)>1) and (shape[high(shape)], shape[high(shape)-1]) and dst.isAssigned(), 'ERROR : Matrix must be square!');
  //h := shape[high(shape)-1];
  //w := shape[high(shape)];
  assert(assigned(dst), 'ERROR : [dst] must be assigned!.');
  for r:=0 to dim-1 do
    for c := 0 to dim -1 do
      if (c>r) or (assigned(mask) and not boolean(mask[c])) then
        dst[r*dim + c] := val

end;

class procedure TQNNSingleOPS.QNNMaskFill(const dst: PSingle; const mask:PLongint; const val: Single; const rows, cols: longint);
var r, c : longint;
begin
  assert(assigned(dst) and assigned(mask), 'ERROR : dst and mask must be assigned.');
  for r :=0 to rows-1 do
    for c := 0 to cols-1 do
      if boolean(mask[c]) then
        dst[r*cols + c] := val
end;

// Adaptive Layer Normalization
class procedure TQNNSingleOPS.QNNAdaLN(const dst, src, bias, scale: PSingle; const seq, hidden: longint; const eps: Single);
var
  i, j:longint;
  inRow, outRow:PSingle;
  Mean, variance, stdInv, norm:Single;
begin
  for i:=0 to seq-1 do begin      // todo priority SIMD
    inRow  := src + i*hidden;
    outRow := dst + i*hidden;
    mean     := QNNMean(hidden, inRow);
    variance := QNNVariance(hidden, inRow, mean);
    stdInv := 1.0/sqrt(variance + EPSILON);
    for j:=0 to hidden-1 do begin
      norm := (inRow[j] - mean)*stdInv;
      outRow[j] := (1 + scale[j])*norm + bias[j]
    end;
  end;

end;

class procedure TQNNSingleOPS.QNNLINEAR_BF16_OR_F32(const dst, src: PSingle;
  const weight: TMemoryBlock; const weight_bf16: TMemoryBlock; const seq,
  srcDim, dstDim: integer);
begin
  assert(weight.isAssigned() or weight_bf16.isAssigned(),'ERROR QNNLINEAR_BF16_OR_F32 : no weight or weight_16 assigned!');
  if weight_bf16.isAssigned() then
    QNNLinearNoBias_BF16(dst, src, weight_bf16, seq, srcDim, dstDim)
  else
    QNNLinearNoBias     (dst, src, weight     , seq, srcDim, dstDim);
end;


class procedure TQNNSingleOPS.QNNUpSampleNearest(const dst, src: PSingle; const batch, channels, H, W, scale_h, scale_w: longint);
var
    outH, outW, b, c, oh, ow, ih, iw, in_idx, out_idx: longint;
begin
    outH := H * scale_h;
    outW := W * scale_w;
    for b := 0 to batch -1 do
      for c := 0 to channels -1 do
        for oh := 0 to outH -1 do
          for ow := 0 to outW -1 do
            begin
              ih := oh div scale_h;
              iw := ow div scale_w;
              in_idx := b * channels * H * W+c * H * W+ih * W+iw;
              out_idx := b * channels * outH * outW+c * outH * outW+oh * outW+ow;
              dst[out_idx] := src[in_idx]
            end
end;

class function TQNNSingleOPS.linearInterpolation(const a, b, t:Single):Single;
begin
  result := a + t*(b-a)
end;

class function TQNNSingleOPS.cubicInterpolation(const a, b, c, d, t:Single):Single;
begin
  //result := b + t*(0.5*c - 0.5*a + t*(a -2.5*b + 2*c -0.5*d + t*(1.5*b - 0.5*a - 1.5*c + 0.5*d))) ;

  result := b + 0.5 * t*(c - a + t*(2.0*a - 5.0*b + 4.0*c - d + t*(3.0*(b - c) + d - a)))
end;

class function TQNNSingleOPS.cubicInterpolation(const b, c, t:Single):Single;
begin
  //result := b + t*(0.5*c - 0.5*a + t*(a -2.5*b + 2*c -0.5*d + t*(1.5*b - 0.5*a - 1.5*c + 0.5*d))) ;

  //result := b + 0.5 * t*(c - a + t*(2.0*a - 5.0*b + 4.0*c - d + t*(3.0*(b - c) + d - a)))
  result := b + 0.5 * t*(c + t*(-5.0*b + 4.0*c + t*(3.0*(b - c))))

end;


class procedure TQNNSingleOPS.QNNUpSample(const dst, src: PSingle; const batch, channels, H, W: longint;
  const scale_h, scale_w: Single; const interpolation: TInterpolation);
var
    outH, outW, b, c, oh, ow, ih, iw, in_idx, out_idx: longint;
    fx, fy, p1, p2, p3, p4: Single;
begin
  // [QNNUpSample] simdify
  assert((scale_w>=1) and (scale_h>=1),'ERROR QNNUpSample: Scales must be larger or equal than 1.0') ;
  assert(interpolation in [iNearest, iLinear, iCubic],'ERROR QNNUpSample: Selected interpolation is not implemented!') ;
  outH := ceil(H * scale_h);
  outW := ceil(W * scale_w);
  if interpolation = iNearest then begin
    for b := 0 to batch -1 do
      for c := 0 to channels -1 do
        for oh := 0 to outH -ceil(scale_h) do begin
          ih := trunc(oh / scale_h);
          for ow := 0 to outW -ceil(scale_w) do
            begin
              iw := trunc(ow / scale_w);
              out_idx := b * channels * outH * outW+c * outH * outW+oh * outW+ow;
              in_idx := b * channels * H * W+c * H * W+ih * W+iw;
              dst[out_idx] := src[in_idx];
            end;
        end;
    exit
  end;
  if interpolation = iLinear then begin
    for b := 0 to batch -1 do
      for c := 0 to channels -1 do
        for oh := 0 to outH - ceil(scale_h)-1 do begin
          fy := oh/scale_h;
          ih := trunc(fy);
          fy := frac(fy);
          for ow := 0 to outW - ceil(scale_w)-1 do
            begin
              fx := ow/scale_w;
              iw := trunc(fx);
              fx := frac(fx);
              out_idx := b * channels * outH * outW + c * outH * outW+oh * outW+ow;
              in_idx := b * channels * H * W+c * H * W+ih * W+iw;
              p1 := linearInterpolation(src[in_idx], src[in_idx+1], fx);
              p2 := linearInterpolation(src[in_idx+W], src[in_idx+W+1], fx);
              dst[out_idx] := linearInterpolation(p1, p2, fy);
            end;
        end;
    exit
  end;
  if interpolation = iCubic then begin
    for b := 0 to batch -1 do
      for c := 0 to channels -1 do
        for oh := 0 to outH - ceil(scale_h)-1 do begin
          fy := oh/scale_h;
          ih := trunc(fy);
          fy := frac(fy);
          for ow := 0 to outW - ceil(scale_w)-1 do
            begin
              fx := ow/scale_w;
              iw := trunc(fx);
              fx := frac(fx);
              out_idx := b * channels * outH * outW + c * outH * outW+oh * outW+ow;
              in_idx := b * channels * H * W+c * H * W+ih * W+iw;
              p1 := cubicInterpolation(src[in_idx], src[in_idx+1], fx);
              p2 := cubicInterpolation(src[in_idx+W], src[in_idx+W+1], fx);
              dst[out_idx] := cubicInterpolation(p1, p2, fy);
            end;
          //fy := oh/scale_h;
          //ih := trunc(fy);
          //fy := frac(fy);
          //if ih<1 then begin
          //  ih:=1 ; fy := -1+fy
          //end else
          //if ih> H-2 then begin
          //  ih := H-2 ; fy := 1
          //end else
          //if ih> H-3 then begin
          //  ih := H-3 ; fy := 1+fy
          //end;
          //for ow := 0 to outW - ceil(scale_w)-1 do
          //  begin
          //    fx := ow/scale_w;
          //    iw := trunc(fx);
          //    fx := frac(fx);
          //    out_idx := b * channels * outH * outW + c * outH * outW+oh * outW+ow;
          //    if iw<1 then begin
          //      iw:=1 ; fx := -1+fx
          //    end else
          //    if iw> W-2 then begin
          //      iw := W-2 ; fx := 1
          //    end else
          //    if iw> W-3 then begin
          //      iw := W-3 ; fx := 1+fx
          //    end;
          //    in_idx := b * channels * H * W+c * H * W+ih * W+iw;
          //    p1 := cubicInterpolation(src[in_idx-W-1], src[in_idx-W], src[in_idx-W+1], src[in_idx-W+2], fx);
          //    p2 := cubicInterpolation(src[in_idx-1], src[in_idx], src[in_idx+1], src[in_idx+2], fx);
          //    p3 := cubicInterpolation(src[in_idx+W-1], src[in_idx+W], src[in_idx+W+1], src[in_idx+W+2], fx);
          //    p4 := cubicInterpolation(src[in_idx+2*W-1], src[in_idx+2*W], src[in_idx+2*W+1], src[in_idx+2*W+2], fx);
          //    dst[out_idx] := cubicInterpolation(p1, p2, p3, p4, fy);
          //  end;
        end;
    exit
  end;

end;


(* Convert spatial latent to patch tokens for the diffusion transformer.
 * Groups each ps x ps spatial block into a single token vector:
 * [batch, channels, H, W] -> [batch, channels*ps*ps, H/ps, W/ps].
 * The transformer operates on these patch tokens, not individual spatial
 * positions, reducing sequence length by ps*ps (4x for ps=2). *)
class procedure TQNNSingleOPS.QNNPatchify(const dst, src: PSingle; const batch, channels, H, W, patch_size: longint);
var outH, outW, {out_ch, }b, c, ph, pw, pi, pj, {ih, iw, }in_idx, {out_c, }out_idx: longint;
begin
    outH := H div patch_size;
    outW := W div patch_size;
    for b := 0 to batch -1 do
      for c := 0 to channels -1 do
        for pi := 0 to patch_size -1 do
          for pj := 0 to patch_size -1 do
            for ph := 0 to outH -1 do
              for pw := 0 to outW -1 do
                begin
                  //ih := ph * patch_size+pi;
                  //iw := pw * patch_size+pj;
                  in_idx := b*channels*outH*patch_size*outW*patch_size + c*outH*patch_size*outW*patch_size + ph*patch_size*outW*patch_size + pi*outW*patch_size + pw*patch_size + pj;
                  out_idx := b*channels*patch_size*patch_size*outH*outW + c*patch_size*patch_size*outH*outW + pi*patch_size*outH*outW + pj*outH*outW + ph*outW + pw;
                  // [batch, channels, outH, patch_size, outW, patch_size]
                  // [batch, channels, patch_size ,patch_size, outH ,outW]
                        //transpose : 0, 1, 3, 5, 2, 4
                  dst[out_idx] := src[in_idx]
                end;
                // [b*channels*H*W + c*H*W + ph*patch_size*W + pw*patch_size + pi*W + pj]
end;

class procedure TQNNSingleOPS.QNNUnpatchify(const dst, src: PSingle; const batch, channels, H, W, patch_size: longint);
var {in_ch, outH, outW, }b, c, ph, pw, pi, pj, {in_c, }in_idx, {oh, ow, }out_idx: longint;
begin
    //in_ch := channels * patch_size * patch_size;
    //outH := H * patch_size;
    //outW := W * patch_size;
    for b := 0 to batch -1 do
      for c := 0 to channels -1 do
        for ph := 0 to H -1 do
          for pw := 0 to W -1 do
            for pi := 0 to patch_size -1 do
              for pj := 0 to patch_size -1 do
                begin
                  in_idx  := b*channels*patch_size*patch_size*H*W + c*patch_size*patch_size*H*W + pi*patch_size*H*W + pj*H*W + ph*W + pw;
                     // [batch, channels, patch_size, patch_size ,H, W]
                  out_idx := b*channels*H*patch_size*W*patch_size + c*H*patch_size*W*patch_size + ph*patch_size*W*patch_size + pi*W*patch_size + pw*patch_size + pj;
                     // [batch, channels, H, patch_size, W, patch_size]
                         // transpose [0, 1, 4, 2, 5, 3]
                  dst[out_idx] := src[in_idx]
                end
end;
(*
class procedure TQNNSingleOPS.QNNPermut(
  const dst, src: PSingle;
  const axisPerm: TArray<byte>;
  const inShape: TArray<int64>; outShape: TArray<int64>;
  inIdx: TArray<int64>; outIdx: TArray<int64>; const lvl: int64;
  inStrides:TArray<int64> = nil; outStrides:TArray<int64> = nil);
var
  i: int64;
  outLinear, inLinear: int64;
begin
  { Iterate all values for this output axis }

  if not assigned(inStrides)  then inStrides := getStrides(inShape);
  if not assigned(outStrides) then outStrides := getStrides(outShape);
  if not assigned(outShape) then setLength(outShape, length(inShape));
  for i:=0 to high(inShape) do
    outShape[i]:= inShape[axisPerm[i]];
  if not assigned(inIdx)  then setLength(inIdx, length(inShape));
  if not assigned(outIdx) then setLength(outIdx, length(outShape));

  if lvl<high(outshape) then begin
    for i := 0 to OutShape[lvl]-1 do
      begin
        OutIdx[lvl] := i;
        InIdx[AxisPerm[lvl]] := i;
        QNNPermut(dst, src,  axisPerm, inShape, OutShape, InIdx, outIdx, lvl+1, inStrides, outStrides);
      end
  end
    else begin
      for i := 0 to OutShape[lvl]-1 do
        begin
          OutIdx[lvl] := i;
          InIdx[AxisPerm[lvl]] := i;
          inLinear := getIndex(InIdx, InStrides);
          outLinear := getIndex(OutIdx, OutStrides);
          dst[outLinear] := src[inLinear];
        end;

      //inLinear  := StridesToLastIndex(InIdx , InStrides);
      //outLinear := StridesToLastIndex(OutIdx, OutStrides);
      //if lvl>1 then lastStride := inStrides[lvl-1] else lastStride := 1;
      //for i := 0 to OutShape[lvl]-1 do
      //  begin
      //    dst[outLinear+i] := src[inLinear + i*lastStride];
      //  end;
    end;
end;


procedure QNNPermutRec(
  const dst, src: PSingle;
  const axisPerm: TArray<byte>;
  const inShape: TArray<int64>; const outShape: TArray<int64>;
  inIdx: TArray<int64>; outIdx: TArray<int64>; const lvl: int64;
  const inStrides: TArray<int64>; const outStrides: TArray<int64>;
  const inBase, outBase: int64);
var
  i, inLinear, outLinear: int64;
begin
  if lvl < high(outShape) then begin
    for i := 0 to outShape[lvl]-1 do begin
      outIdx[lvl] := i;
      inIdx[axisPerm[lvl]] := i;
      QNNPermutRec(dst, src, axisPerm, inShape, outShape,
                   inIdx, outIdx, lvl+1, inStrides, outStrides,
                   inBase  + i * inStrides[axisPerm[lvl]],
                   outBase + i * outStrides[lvl]);
    end;
  end
  else begin
    inLinear  := inBase;
    outLinear := outBase;
    for i := 0 to outShape[lvl]-1 do begin
      dst[outLinear] := src[inLinear];
      Inc(outLinear, outStrides[lvl]);
      Inc(inLinear,  inStrides[axisPerm[lvl]]);
    end;
  end;
end;


class procedure TQNNSingleOPS.QNNPermut(
  const dst, src: PSingle;
  const axisPerm: TArray<byte>;
  const inShape: TArray<int64>; outShape: TArray<int64>;
  inIdx: TArray<int64> = nil; outIdx: TArray<int64> = nil; const lvl: int64 = 0;
  inStrides: TArray<int64> = nil; outStrides: TArray<int64> = nil);
var
  i: int64;
begin
  if not assigned(inStrides)  then inStrides := getStrides(inShape);
  if not assigned(outShape) then outShape := Copy(inShape);
  for i := 0 to high(inShape) do
    outShape[i] := inShape[axisPerm[i]];
  if not assigned(outStrides) then outStrides := getStrides(outShape);
  if not assigned(inIdx)  then setLength(inIdx, length(inShape));
  if not assigned(outIdx) then setLength(outIdx, length(outShape));

  QNNPermutRec(dst, src, axisPerm, inShape, outShape,
               inIdx, outIdx, 0, inStrides, outStrides, 0, 0);
end;
*)

class procedure TQNNSingleOPS.QNNPermut(const dst, src: PSingle;
  const axisPerm: TArray<byte>; const inShape: TArray<int64>;
  var outShape: TArray<Int64>);
var
  i, lvl, {ndims, }total: int64;
  outLinear, inLinear: int64;
  oShape, inIdx, outIdx, inStrides, outStrides: TArray<int64>;

begin
  inStrides := getStrides(inShape);
  oShape  := Copy(inShape);
  for i := 0 to high(inShape) do
    oShape[i] := inShape[axisPerm[i]];
  outStrides := getStrides(oShape);
  setLength(inIdx,  length(inShape));   // setLength will initiate the array to zero
  setLength(outIdx, length(oShape));  // setLength will initiate the array to zero

  //ndims := length(oShape);
  total := product(oShape);
  //for i := 0 to ndims-1 do total := total * oShape[i];

  //for i := 0 to ndims-1 do begin inIdx[i] := 0; outIdx[i] := 0; end;
  outLinear := 0;
  inLinear  := 0;

  for i := 0 to total-1 do begin
    dst[outLinear] := src[inLinear];

    lvl := high(oShape);
    while (lvl >= 0) and (outIdx[lvl] + 1 >= oShape[lvl]) do begin
      Dec(outLinear, (oShape[lvl]-1) * outStrides[lvl]);
      Dec(inLinear,  (oShape[lvl]-1) * inStrides[axisPerm[lvl]]);
      outIdx[lvl] := 0;
      Dec(lvl);
    end;
    if lvl >= 0 then begin
      Inc(outIdx[lvl]);
      //inIdx[axisPerm[lvl]] := outIdx[lvl];
      Inc(outLinear, outStrides[lvl]);
      Inc(inLinear,  inStrides[axisPerm[lvl]]);
    end;
  end;
  if assigned(outShape) then outShape:=oShape
end;

// ============================================================================
// QNNReduce DRAFT (commented, not active).
//
// numpy-style tensor reduction over one or more axes.
//   - outShape = inShape with reduceAxes removed; remaining dims keep original
//     order (numpy behaviour).
//   - For each output element it folds the whole reduced volume via the binary
//     combiner reduceCb:  acc = src[first]; acc = reduceCb(acc, src[next]) ...
//   - divideByCount=True => mean: divide the fold result by the total number of
//     reduced elements (product of the reduced axis sizes). Only meaningful when
//     reduceCb is a sum-combiner; caller's responsibility otherwise.
//   - dst must be pre-allocated to product(outShape) elements (scalar output => 1).
//   - The reduced shape is returned in the `out outShape` parameter.
//
// Validation:
//   - each axis in reduceAxes must satisfy  0 <= axis < length(inShape)
//   - no duplicate axes
//   - empty reduceAxes => identity (copies src to dst); reducing ALL axes yields
//     a single scalar element.
//
// Callback type (declare once near the class):
//   TReduceFunc = function(const a, b: Single): Single;
// ============================================================================

class procedure TQNNSingleOPS.QNNReduce(const dst, src: PSingle; const inShape,
  reduceAxes: TArray<int64>; const reduceCb: TReduceFunc;
  const divideByCount: boolean; out outShape: TArray<int64>;
  const keepDims: boolean);
var
  ndims, outNdim, na, i, j, d, oLin, lvl, base, extra, t, reduceCount, st, totalOut: int64;
  inStrides, dimMapping, rIdx, oIdx: TArray<int64>;
  toReduce: TArray<boolean>;
  acc, invCount: Single;
begin
  ndims := length(inShape);
  na    := length(reduceAxes);

  // nothing to reduce => identity copy (outShape = inShape, keepDims is irrelevant)
  if na = 0 then begin
    outShape := Copy(inShape);
    QNNCopy(dst, src, product(inShape));
    exit;
  end;

  // validate & mark reduced axes
  setLength(toReduce, ndims);
  for i := 0 to ndims-1 do toReduce[i] := False;
  for j := 0 to na-1 do begin
    d := reduceAxes[j];
    Assert((d >= 0) and (d < ndims), Format('QNNReduce: axis %d out of range [0..%d]', [d, ndims-1]));
    Assert(not toReduce[d], Format('QNNReduce: duplicate axis %d', [d]));
    toReduce[d] := True;
  end;

  // build dimMapping (output dim -> input dim) and outShape
  if keepDims then begin
    outNdim := ndims;
    setLength(outShape, ndims);
    setLength(dimMapping, ndims);
    for i := 0 to ndims-1 do begin
      dimMapping[i] := i;
      if toReduce[i] then outShape[i] := 1
      else outShape[i] := inShape[i];
    end;
  end else begin
    outNdim := 0;
    for i := 0 to ndims-1 do if not toReduce[i] then Inc(outNdim);
    setLength(outShape, outNdim);
    setLength(dimMapping, outNdim);
    j := 0;
    for i := 0 to ndims-1 do
      if not toReduce[i] then begin
        dimMapping[j] := i;
        outShape[j] := inShape[i];
        Inc(j);
      end;
  end;

  totalOut := product(outShape);
  if totalOut = 0 then exit;

  inStrides := getStrides(inShape);

  reduceCount := 1;
  for j := 0 to na-1 do reduceCount := reduceCount * inShape[reduceAxes[j]];
  Assert(reduceCount > 0, 'QNNReduce: reduced volume is empty');
  if divideByCount then invCount := 1.0 / reduceCount;

  setLength(oIdx, outNdim);
  for i := 0 to outNdim-1 do oIdx[i] := 0;
  setLength(rIdx, na);

  base := 0;
  for oLin := 0 to totalOut-1 do begin
    acc := src[base];
    if na = 1 then begin
      st := inStrides[reduceAxes[0]];
      for t := 1 to reduceCount-1 do
        acc := reduceCb(acc, src[base + t*st]);
    end
    else begin
      for j := 0 to na-1 do rIdx[j] := 0;
      extra := 0;
      for t := 1 to reduceCount-1 do begin
        j := na-1;
        //for j := na-1 downto 0 do begin
        //  if rIdx[j] + 1 < inShape[reduceAxes[j]] then break;
        //  Dec(extra, rIdx[j] * inStrides[reduceAxes[j]]);
        //  rIdx[j] := 0;
        //end;
        while (j >= 0) and (rIdx[j] + 1 >= inShape[reduceAxes[j]]) do begin
          Dec(extra, rIdx[j] * inStrides[reduceAxes[j]]);
          rIdx[j] := 0;
          Dec(j);
        end;
        Inc(rIdx[j]);
        Inc(extra, inStrides[reduceAxes[j]]);
        acc := reduceCb(acc, src[base + extra]);
      end;
    end;

    if divideByCount then acc := acc * invCount;
    dst[oLin] := acc;

    // advance kept-dims odometer (incremental base, no div/mod)
    lvl := outNdim-1;
    while (lvl >= 0) and (oIdx[lvl] + 1 >= outShape[lvl]) do begin
      Dec(base, (outShape[lvl]-1) * inStrides[dimMapping[lvl]]);
      oIdx[lvl] := 0;
      Dec(lvl);
    end;
    if lvl >= 0 then begin
      Inc(oIdx[lvl]);
      Inc(base, inStrides[dimMapping[lvl]]);
    end;
  end;
end;

class procedure TQNNSingleOPS.QNNReduce(const dst, src: PSingle; const inShape,
  reduceAxes: TArray<int64>; const reduceOp: TReduceOp;
  const divideByCount: boolean; out outShape: TArray<int64>;
  const keepDims: boolean);
var
  ndims, outNdim, na, i, j, d, oLin, lvl, base, extra, t, reduceCount, st, totalOut: int64;
  inStrides, dimMapping, rIdx, oIdx: TArray<int64>;
  toReduce: TArray<boolean>;
  acc, v, invCount: Single;
  rowPtr: PSingle;
begin
  ndims := length(inShape);
  na    := length(reduceAxes);

  // nothing to reduce => identity copy (outShape = inShape, keepDims is irrelevant)
  if na = 0 then begin
    outShape := Copy(inShape);
    QNNCopy(dst, src, product(inShape));
    exit;
  end;

  setLength(toReduce, ndims);
  for i := 0 to ndims-1 do toReduce[i] := False;
  for j := 0 to na-1 do begin
    d := reduceAxes[j];
    Assert((d >= 0) and (d < ndims), Format('QNNReduce: axis %d out of range [0..%d]', [d, ndims-1]));
    Assert(not toReduce[d], Format('QNNReduce: duplicate axis %d', [d]));
    toReduce[d] := True;
  end;

  // build dimMapping (output dim -> input dim) and outShape
  if keepDims then begin
    outNdim := ndims;
    setLength(outShape, ndims);
    setLength(dimMapping, ndims);
    for i := 0 to ndims-1 do begin
      dimMapping[i] := i;
      if toReduce[i] then outShape[i] := 1
      else outShape[i] := inShape[i];
    end;
  end else begin
    outNdim := 0;
    for i := 0 to ndims-1 do if not toReduce[i] then Inc(outNdim);
    setLength(outShape, outNdim);
    setLength(dimMapping, outNdim);
    j := 0;
    for i := 0 to ndims-1 do
      if not toReduce[i] then begin
        dimMapping[j] := i;
        outShape[j] := inShape[i];
        Inc(j);
      end;
  end;

  totalOut := product(outShape);
  if totalOut = 0 then exit;

  inStrides := getStrides(inShape);

  reduceCount := 1;
  for j := 0 to na-1 do reduceCount := reduceCount * inShape[reduceAxes[j]];
  Assert(reduceCount > 0, 'QNNReduce: reduced volume is empty');
  if divideByCount then invCount := 1.0 / reduceCount;

  setLength(oIdx, outNdim);
  for i := 0 to outNdim-1 do oIdx[i] := 0;
  setLength(rIdx, na);

  base := 0;
  for oLin := 0 to totalOut-1 do begin
    rowPtr := @src[base];

    if (na = 1) and (reduceCount <= MaxInt) and (inStrides[reduceAxes[0]] <= MaxInt) then begin
      // single-axis fast path: reuse SIMD-capable helpers (AVX2 on x86_64)
      st := inStrides[reduceAxes[0]];
      case reduceOp of
        ropSum : acc := QNNSum  (reduceCount, rowPtr, st);
        ropMax : acc := QNNMax  (reduceCount, rowPtr, nil, st);
        ropMin : acc := QNNMin  (reduceCount, rowPtr, nil, st);
        ropProd: begin
                   acc := 1.0;
                   if st = 1 then
                     for t := 0 to reduceCount-1 do acc := acc * rowPtr[t]
                   else
                     for t := 0 to reduceCount-1 do acc := acc * rowPtr[t*st];
                 end;
      end;
    end
    else if na = 1 then begin
      // single axis, too large for the integer helpers - scalar strided fold
      st := inStrides[reduceAxes[0]];
      acc := rowPtr[0];
      case reduceOp of
        ropSum : for t := 1 to reduceCount-1 do acc := acc + rowPtr[t*st];
        ropMax : for t := 1 to reduceCount-1 do if rowPtr[t*st] > acc then acc := rowPtr[t*st];
        ropMin : for t := 1 to reduceCount-1 do if rowPtr[t*st] < acc then acc := rowPtr[t*st];
        ropProd: for t := 1 to reduceCount-1 do acc := acc * rowPtr[t*st];
      end;
    end
    else begin
      // multi-axis: inline scalar fold with incremental offset update
      for j := 0 to na-1 do rIdx[j] := 0;
      extra := 0;
      acc := src[base];
      for t := 1 to reduceCount-1 do begin
        j := na-1;
        while (j >= 0) and (rIdx[j] + 1 >= inShape[reduceAxes[j]]) do begin
          Dec(extra, rIdx[j] * inStrides[reduceAxes[j]]);
          rIdx[j] := 0;
          Dec(j);
        end;
        Inc(rIdx[j]);
        Inc(extra, inStrides[reduceAxes[j]]);
        v := rowPtr[extra];
        case reduceOp of
          ropSum : acc := acc + v;
          ropMax : if v > acc then acc := v;
          ropMin : if v < acc then acc := v;
          ropProd: acc := acc * v;
        end;
      end;
    end;

    if divideByCount then acc := acc * invCount;
    dst[oLin] := acc;

    // advance kept-dims odometer (incremental base, no div/mod)
    lvl := outNdim-1;
    while (lvl >= 0) and (oIdx[lvl] + 1 >= outShape[lvl]) do begin
      Dec(base, (outShape[lvl]-1) * inStrides[dimMapping[lvl]]);
      oIdx[lvl] := 0;
      Dec(lvl);
    end;
    if lvl >= 0 then begin
      Inc(oIdx[lvl]);
      Inc(base, inStrides[dimMapping[lvl]]);
    end;
  end;
end;

// [NEW:QNNReduceVec] vector-run reduction overload.
// Numpy-style reduction over one or more axes using SIMD-friendly fold callbacks:
//   reduceCbVec(N, src, stride)  folds the strided run  src[0], src[s], src[2s],
//                                ... back to a Single (e.g. a QNNSum/QNNMax wrapper).
//   reduceCbBin(a, b)            combines two partial results when the reduced axes
//                                span more than one strided run (e.g. add, max).
//                                May be nil when the whole reduced slice is a single
//                                strided run (Asserted if actually needed).
// Exactly ONE reduceCbVec() call per output element whenever:
//   - a single axis is reduced (any position):   stride = inStrides[axis]
//   - the reduced axes (as a SET) are the trailing {ndims-na .. ndims-1} dims:
//     contiguous run -> stride 1, zero copy
//   - every reduced axis but the innermost one has size 1: the reduced volume
//     collapses onto that single axis (stride = inStrides[innermost])
// Any OTHER multi-axis slicing decomposes buffer-free into strided fibers along
// the innermost reduced axis with size > 1; their partial results are recombined
// pairwise with reduceCbBin. reduceCount and run strides must fit in longint
// (callback params); asserted at runtime.
class procedure TQNNSingleOPS.QNNReduce(const dst, src: PSingle; const inShape,
  reduceAxes: TArray<int64>; const reduceCbVec: TReduceVecCb; const reduceCbBin: TReduceFunc;
  const divideByCount: boolean; out outShape: TArray<int64>;
  const keepDims: boolean);
var
  ndims, outNdim, na, i, j, d, oLin, lvl, base, st, runN, p, fiberN, nCombos, off, combo, totalOut, reduceCount: int64;
  inStrides, dimMapping, oIdx, qDim, qSz, qSt, qIdx: TArray<int64>;
  toReduce: TArray<boolean>;
  acc, invCount: Single;
  useSingleCall, contiguous: boolean;
begin
  ndims := length(inShape);
  na    := length(reduceAxes);

  // nothing to reduce => identity copy (outShape = inShape)
  if na = 0 then begin
    outShape := Copy(inShape);
    QNNCopy(dst, src, product(inShape));
    exit;
  end;

  // validate & mark reduced axes
  setLength(toReduce, ndims);
  for i := 0 to ndims-1 do toReduce[i] := False;
  for j := 0 to na-1 do begin
    d := reduceAxes[j];
    Assert((d >= 0) and (d < ndims), Format('QNNReduce: axis %d out of range [0..%d]', [d, ndims-1]));
    Assert(not toReduce[d], Format('QNNReduce: duplicate axis %d', [d]));
    toReduce[d] := True;
  end;

  // build dimMapping (output dim -> input dim) and outShape
  if keepDims then begin
    outNdim := ndims;
    setLength(outShape, ndims);
    setLength(dimMapping, ndims);
    for i := 0 to ndims-1 do begin
      dimMapping[i] := i;
      if toReduce[i] then outShape[i] := 1
      else outShape[i] := inShape[i];
    end;
  end else begin
    outNdim := 0;
    for i := 0 to ndims-1 do if not toReduce[i] then Inc(outNdim);
    setLength(outShape, outNdim);
    setLength(dimMapping, outNdim);
    j := 0;
    for i := 0 to ndims-1 do
      if not toReduce[i] then begin
        dimMapping[j] := i;
        outShape[j] := inShape[i];
        Inc(j);
      end;
  end;

  totalOut := product(outShape);
  if totalOut = 0 then exit;

  inStrides := getStrides(inShape);

  reduceCount := 1;
  for j := 0 to na-1 do reduceCount := reduceCount * inShape[reduceAxes[j]];
  Assert(reduceCount > 0, 'QNNReduce: reduced volume is empty');
  Assert(reduceCount <= MaxInt, 'QNNReduceVec: reduced run exceeds 2^31-1 elements');

  // plan the fold: ONE reduceCbVec call when the whole reduced slice is a single run
  // (single axis, trailing-block contiguous, or volume collapsed onto one axis);
  // otherwise decompose into strided fibers along the innermost reduced axis with
  // size>1 and recombine the partials pairwise with reduceCbBin.
  useSingleCall := True;
  nCombos := 1;
  if na = 1 then begin
    // any single axis (in-between axis => stride fold; last axis => stride 1)
    runN := inShape[reduceAxes[0]];
    st   := inStrides[reduceAxes[0]];
  end else begin
    // reduced axes as a SET are the trailing block => contiguous, zero-copy run
    contiguous := True;
    for i := 0 to na-1 do
      if not toReduce[ndims - na + i] then begin
        contiguous := False;
        break;
      end;
    if contiguous then begin
      runN := reduceCount;
      st   := 1;
    end else begin
      // strided fiber = innermost reduced axis with size > 1
      p := -1;
      for j := 0 to na-1 do
        if (inShape[reduceAxes[j]] > 1) and ((p = -1) or (reduceAxes[j] > p)) then
          p := reduceAxes[j];
      if p = -1 then begin
        // every reduced axis has size 1 => reduced volume is a single element
        runN := 1;
        st   := 1;
      end else begin
        fiberN  := inShape[p];                // elements per strided fiber
        nCombos := reduceCount div fiberN;    // fibers across the other reduced axes
        if nCombos = 1 then begin
          // all other reduced axes are size 1 => the one strided run covers it all
          runN := fiberN;
          st   := inStrides[p];
        end else begin
          useSingleCall := False;
          st := inStrides[p];
          Assert(Assigned(reduceCbBin),
            'QNNReduceVec: multi-axis strided reduce requires a binary combine callback (reduceCbBin)');
          // Q = reduced axes minus p (odometer over their combined offsets)
          setLength(qDim, na-1);
          setLength(qSz,  na-1);
          setLength(qSt,  na-1);
          setLength(qIdx, na-1);
          j := 0;
          for i := 0 to na-1 do
            if reduceAxes[i] <> p then begin
              qDim[j] := reduceAxes[i];
              qSz[j]  := inShape[qDim[j]];
              qSt[j]  := inStrides[qDim[j]];
              Inc(j);
            end;
        end;
      end;
    end;
  end;
  Assert(st <= MaxInt, 'QNNReduceVec: reduced run stride exceeds 2^31-1');

  if divideByCount then invCount := 1.0 / reduceCount;

  setLength(oIdx, outNdim);
  for i := 0 to outNdim-1 do oIdx[i] := 0;

  base := 0;
  for oLin := 0 to totalOut-1 do begin
    if useSingleCall then
      acc := reduceCbVec(runN, src + base, st)
    else begin
      // fold each other-reduced-axis combo's strided fiber, combine pairwise
      for j := 0 to na-2 do qIdx[j] := 0;
      off := 0;
      acc := reduceCbVec(fiberN, src + base, st);
      for combo := 1 to nCombos-1 do begin
        j := na-2;
        while (j >= 0) and (qIdx[j] + 1 >= qSz[j]) do begin
          Dec(off, (qSz[j]-1) * qSt[j]);
          qIdx[j] := 0;
          Dec(j);
        end;
        Inc(qIdx[j]);
        Inc(off, qSt[j]);
        acc := reduceCbBin(acc, reduceCbVec(fiberN, src + base + off, st));
      end;
    end;

    if divideByCount then acc := acc * invCount;
    dst[oLin] := acc;

    // advance kept-dims odometer (incremental base, no div/mod)
    lvl := outNdim-1;
    while (lvl >= 0) and (oIdx[lvl] + 1 >= outShape[lvl]) do begin
      Dec(base, (outShape[lvl]-1) * inStrides[dimMapping[lvl]]);
      oIdx[lvl] := 0;
      Dec(lvl);
    end;
    if lvl >= 0 then begin
      Inc(oIdx[lvl]);
      Inc(base, inStrides[dimMapping[lvl]]);
    end;
  end;
end;

// [NEW:QNNBroadcastCombine] elementwise binary-callback with numpy/torch broadcasting
// Broadcasted element-wise binary-callback op (numpy/torch broadcasting).
// dst[i] = cb(src_a[i], ref_b[i]) where src/ref are right-aligned; any size-1
// dim is stretched (broadcast) to match the other operand, numpy rules.
class procedure TQNNSingleOPS.QNNBroadcastCombine(const dst, src, ref: PSingle;
  const srcShape, refShape: TArray<int64>; const cb: TReduceFunc;
  out outShape: TArray<int64>);
var
  nd, i, lvl, oLin, totalOut, srcOff, refOff: int64;
  sPad, rPad, srcStrides, refStrides, oIdx: TArray<int64>;
begin
  nd := length(srcShape);
  if length(refShape) > nd then nd := length(refShape);

  if nd = 0 then begin
    // both scalars
    outShape := nil;
    dst[0] := cb(src^, ref^);
    exit;
  end;

  // right-align both shapes onto rank nd, padding leading dims with 1
  setLength(sPad, nd);
  setLength(rPad, nd);
  for i := 0 to nd-1 do begin
    sPad[i] := 1;
    rPad[i] := 1;
  end;
  for i := 0 to length(srcShape)-1 do
    sPad[nd - length(srcShape) + i] := srcShape[i];
  for i := 0 to length(refShape)-1 do
    rPad[nd - length(refShape) + i] := refShape[i];

  // validate compatibility and build outShape
  setLength(outShape, nd);
  for i := 0 to nd-1 do begin
    if (sPad[i] = rPad[i]) or (sPad[i] = 1) or (rPad[i] = 1) then begin
      outShape[i] := sPad[i];
      if rPad[i] > outShape[i] then outShape[i] := rPad[i];
    end
    else begin
      Assert(False, Format('QNNBroadcastCombine: dim %d incompatible (%d vs %d)', [i, sPad[i], rPad[i]]));
      outShape[i] := sPad[i];
    end;
  end;

  totalOut := product(outShape);
  if totalOut = 0 then exit;

  // strides over the padded shapes; zero the strides of broadcast (size-1) dims
  srcStrides := getStrides(sPad);
  refStrides := getStrides(rPad);
  for i := 0 to nd-1 do begin
    if sPad[i] = 1 then srcStrides[i] := 0;
    if rPad[i] = 1 then refStrides[i] := 0;
  end;

  // walk the output in row-major order maintaining both cursors incrementally
  setLength(oIdx, nd);
  for i := 0 to nd-1 do oIdx[i] := 0;
  srcOff := 0;
  refOff := 0;
  for oLin := 0 to totalOut-1 do begin
    dst[oLin] := cb(src[srcOff], ref[refOff]);

    // advance output odometer (incremental cursors, no div/mod)
    lvl := nd-1;
    while (lvl >= 0) and (oIdx[lvl] + 1 >= outShape[lvl]) do begin
      Dec(srcOff, (outShape[lvl]-1) * srcStrides[lvl]);
      Dec(refOff, (outShape[lvl]-1) * refStrides[lvl]);
      oIdx[lvl] := 0;
      Dec(lvl);
    end;
    if lvl >= 0 then begin
      Inc(oIdx[lvl]);
      Inc(srcOff, srcStrides[lvl]);
      Inc(refOff, refStrides[lvl]);
    end;
  end;
end;
// [NEW:QNNBroadcastCombine]
// [NEW:QNNBroadcastCombineVec] vector-callback overload: same numpy/torch broadcast,
// but instead of one cb() call per element it issues one cbVec() call per run.
// Trailing dims where NEITHER operand broadcasts merge into a single stride(1,1) call;
// if the fast dim itself is broadcast for one operand, a single cbVec(.., s1, s2) call
// still covers the whole dim (stride 0 = operand is constant across the run). s1/s2 are 0 or 1.
class procedure TQNNSingleOPS.QNNBroadcastCombine(const dst, src, ref: PSingle;
  const srcShape, refShape: TArray<int64>; const cbVec: TCombineVecCb;
  out outShape: TArray<int64>);
var
  nd, i, k, lvl, nbc, blockDims, runLen, outerStart, outer, fast, oLin, totalOut, s1, s2, srcOff, refOff: int64;
  sPad, rPad, srcStrides, refStrides, oIdx: TArray<int64>;
begin
  nd := length(srcShape);
  if length(refShape) > nd then nd := length(refShape);

  if nd = 0 then begin
    // both scalars
    outShape := nil;
    cbVec(1, dst, src, ref, 1, 1);
    exit;
  end;

  // right-align both shapes onto rank nd, padding leading dims with 1
  setLength(sPad, nd);
  setLength(rPad, nd);
  for i := 0 to nd-1 do begin
    sPad[i] := 1;
    rPad[i] := 1;
  end;
  for i := 0 to length(srcShape)-1 do
    sPad[nd - length(srcShape) + i] := srcShape[i];
  for i := 0 to length(refShape)-1 do
    rPad[nd - length(refShape) + i] := refShape[i];

  // validate compatibility and build outShape
  setLength(outShape, nd);
  for i := 0 to nd-1 do begin
    if (sPad[i] = rPad[i]) or (sPad[i] = 1) or (rPad[i] = 1) then begin
      outShape[i] := sPad[i];
      if rPad[i] > outShape[i] then outShape[i] := rPad[i];
    end
    else begin
      Assert(False, Format('QNNBroadcastCombine: dim %d incompatible (%d vs %d)', [i, sPad[i], rPad[i]]));
      outShape[i] := sPad[i];
    end;
  end;

  totalOut := product(outShape);
  if totalOut = 0 then exit;

  // strides over the padded shapes; zero the strides of broadcast (size-1) dims
  srcStrides := getStrides(sPad);
  refStrides := getStrides(rPad);
  for i := 0 to nd-1 do begin
    if sPad[i] = 1 then srcStrides[i] := 0;
    if rPad[i] = 1 then refStrides[i] := 0;
  end;

  // trailing dims where neither operand broadcasts form one contiguous (1,1) call
  fast := nd-1;
  nbc  := 0;
  for i := fast downto 0 do begin
    if (sPad[i] = 1) or (rPad[i] = 1) then break;
    Inc(nbc);
  end;

  if nbc > 0 then begin
    blockDims := nbc;
    s1 := 1;
    s2 := 1;
  end
  else begin
    blockDims := 1;                        // fast dim is broadcast for >=1 operand
    s1 := 0; if sPad[fast] > 1 then s1 := 1;
    s2 := 0; if rPad[fast] > 1 then s2 := 1;
  end;

  runLen    := 1;                          // elements handled per cbVec call
  for i := nd-blockDims to nd-1 do runLen := runLen * outShape[i];

  outerStart := nd - blockDims;            // odometer runs over these leading dims
  outer      := 1;
  for i := 0 to outerStart-1 do outer := outer * outShape[i];

  setLength(oIdx, outerStart);
  for i := 0 to outerStart-1 do oIdx[i] := 0;
  srcOff := 0;
  refOff := 0;
  oLin   := 0;
  for k := 0 to outer-1 do begin
    cbVec(runLen, @dst[oLin], @src[srcOff], @ref[refOff], s1, s2);

    // advance outer-dims odometer (incremental cursors, no div/mod)
    lvl := outerStart-1;
    while (lvl >= 0) and (oIdx[lvl] + 1 >= outShape[lvl]) do begin
      Dec(srcOff, (outShape[lvl]-1) * srcStrides[lvl]);
      Dec(refOff, (outShape[lvl]-1) * refStrides[lvl]);
      oIdx[lvl] := 0;
      Dec(lvl);
    end;
    if lvl >= 0 then begin
      Inc(oIdx[lvl]);
      Inc(srcOff, srcStrides[lvl]);
      Inc(refOff, refStrides[lvl]);
    end;
    Inc(oLin, runLen);
  end;
end;
// [NEW:QNNBroadcastCombineVec]


//var
//  i, newLvl, dst_stride: int64;
//  src_start, dst_start:PSingle;
//  newStrides, oldStrides: Tarray<int64>;
//begin
{  if not assigned(newShape) then begin
    setLength(newShape, length(oldShape));
    setLength(indicies, length(oldShape));
    setLength(newIndicies, length(oldShape));
    for i := 0 to High(axis) do
      newShape[axis[i]] := oldShape[i];
  end;
  newStrides := getStrides(newShape);
  oldStrides := getStrides(oldShape);
  if lvl < high(oldShape) then
    for i := 0 to oldShape[lvl] - 1 do begin
      indicies[lvl] := i;
      newIndicies[axis[lvl]] := i;
      QNNPermute(dst, src, axis, oldShape, newShape, Indicies, newIndicies, lvl + 1)
    end
  else begin// lvl == high(FShape)
    newLvl := axis[lvl];

    indicies[lvl] := 0;
    src_start := src + getIndex(indicies, oldStrides);

    newIndicies[newLvl] := 0;
    i := getIndex(newIndicies, newStrides);
    dst_start := dst + i;

    newIndicies[newLvl] := oldShape[lvl];
    dst_stride := (getIndex(newIndicies, newStrides) - i) div oldShape[lvl];

    for i := 0 to oldShape[lvl] - 1 do begin
      //indicies[lvl] := i;
      //newIndicies[newLvl] := i;
      //dst.Data[dst.getIndex(newIndicies)] := src.Data[src.getIndex(indicies)];
     dst_start[i*dst_stride] := src_start[i];
    end;
  end;
}
//end;


class procedure TQNNSingleOPS.QNNCopy(const dst, src:PSingle; const N:integer);
begin
  move(src^, dst^, N*sizeOf(Single))
end;

class procedure TQNNSingleOPS.QNNCopy(const dst, src: PByte; const N: integer);
begin
  move(src^, dst^, N)
end;

class procedure TQNNSingleOPS.QNNCopyStrided(const dst: PSingle; const dstStride: integer; const src: PSingle; const srcStride: integer; const N: integer);
var i: integer;
begin
  if dstStride*srcStride=1 then
    move(src^, dst^, N*sizeOf(Single))
  else if dstStride=1 then
    for i:=0 to N-1 do dst[i]:=src[i*srcStride]
  else
    for i:=0 to N-1 do dst[i*dstStride]:=src[i*srcStride]
end;

class procedure TQNNSingleOPS.QNNFill(const dst: PSingle; const val: Single; const N: integer; const stride: integer);
var i:integer;
begin
  if (val=0) and (stride=1) then
    FillChar(dst^, N*SizeOf(Single), 0)
  else
    for i:=0 to N-1 do dst[i*stride]:= val
end;

class procedure TQNNSingleOPS.QNNlinSpace(const dst: PSingle; const start,
  stop: Single; const N: integer; const incEndPoint: boolean;
  const stride: integer);
var
  i: longint;
  delta, NN : single;
begin
  if (N<=0) then exit;
  if start = stop then begin
    QNNFill(dst, start, N, stride);
    exit
  end;
  delta := stop - start;
  if incEndPoint then NN := N - 1 else NN := N;
  dst[0] := start;
  for i:=1 to N-1 do
    dst[i*stride] := start + delta * i / NN
end;

class procedure TQNNSingleOPS.QNNBroadcast(const dst: PSingle;
  const src: PSingle; const srcSize, N: integer; const stride: integer);
var i:integer;
begin
   for i:= 0 to N-1 do
       move(src^, dst[i*stride*srcSize], srcSize*sizeof(single))
end;



const
  {$if defined(MSWINDOWS)}
  blaslib = 'openblas.dll';
  blaslib64 = 'openblas_64.dll';
  {$elseif defined(LINUX)}
  blaslib = 'openblas.so';
  blaslib64 = 'openblas64.so';
  {$elseif defined(MACOS) or defined(DARWIN)}
  blaslib = 'libopenblas.dylib';
  blaslib64 = 'libopenblas_64.dylib';
  {$endif}

(*
procedure s2b(const a:TArray<single>; const result : TArray<byte>);
var
  i: Integer;
  v : single;
begin
  assert(length(a)=length(result));
  //result := nil;
  //setLength(result, length(a));
  for i:= 0 to high(a) do begin
    if a[i]>1 then v:=1 else
    if a[i]<0 then v:=0 else v := a[i];
    result[i] := round(v*255)
  end;
end;

procedure b2s(const a:TArray<byte>; const result : TArray<single>);
var
  i: Integer;
begin
  assert(length(a)=length(result));
  //result := nil;
  //setLength(result, length(a));
  for i:= 0 to high(a) do
    result[i] := a[i]/255
end;

const scale = 40;
  WW = 11;
  HH = 10;
var
  im1, om1:  TArray<byte>;
  im2, om2 : TArray<single>;
  i : longint;
*)

class procedure TQNNSingleOPS.printStat(const src:PSingle; const N:longint);
const DECIMALS =3;
var mi, ma, ami, ama, mean, stddev:Single;
  argma, argmi : longint;
begin
  mi := QNNMin(N, src, @argmi);
  ma := QNNMax(N, src, @argma);
  ami := QNNMinAbs(N, src);
  ama := QNNMaxAbs(N, src);
  mean := QNNMean(N, src);
  stdDev := sqrt(QNNVariance(N, src, mean));
   writeln('[', N,']', 'Min :', mi:1:DECIMALS,'@',argmi, ', Max:', ma:1:DECIMALS,'@',argma,', minAbs:', ami:1:DECIMALS,', maxAbs:', ama:1:DECIMALS,', mean:'
  , mean:1:DECIMALS, ', stddev:', stddev:1:DECIMALS);
end;

procedure printStat(const src: TMemoryBlock);
begin
  case src.DataType of
    dtf32 : TQNNSingleOPS.printStat(src, src.count);
  else
    assert(false, 'printStat : datatype not implemented!')
  end;
end;

class procedure TQNNSingleOPS.printCompare(const N:longint; const src1, src2:PSingle; const isSumSqrDiff:boolean =false);
var
  md,out1,out2: single;
  isDiff:boolean;
const L_EPSILON = 3e-3;
begin
  assert(assigned(src1) and assigned(src2), 'ERROR : src1 and src2 must be assigned');
  writeln('');
  printStat(src1, N);
  printStat(src2, N);
  if isSumSqrDiff then begin
    md := QNNSqrDistance(N, src1, src2);
    isDiff := md>L_EPSILON;
    writeln('SqrDistance :',ifthen(isDiff, setColor4(colorPurple),setColor4(colorLime)), md:1:5, resetColor);
    if isDiff then readln;
  end else begin
    md := QNNMaxAbsDiff2(N, src1, src2, out1, out2);
    isDiff := md>L_EPSILON;
    writeln('MaxAbsDiff :',ifthen(isDiff, setColor4(colorPurple),setColor4(colorLime)), md:1:5, resetColor, ' max src1 :', out1:1:6, ' max src2:', out2:1:6);
    if isDiff then readln;
  end;
end;

{
procedure writeTensor(const buf:TMemoryBlock);
var f: file; rt:integer;
begin
  assignFile(f, 'c:\development\tensor.1');
  Rewrite(f, sizeof(single));
  BlockWrite(f, PSingle(buf)^, buf.count(), rt);
  closefile(f);
  assert(rt = buf.Count(), 'Unmatch blocksize write');
end;

function readTensor(): TMemoryBlock;
var f:File; rd:integer;
begin
  assignFile(f, 'c:\development\tensor');
  reset(f, sizeof(single));
  result := TMemoryBlock.Create(fileSize(f), 'readTensor ' + TGUID.NewGuid.ToString() );
  BlockRead(f, PSingle(result)^, result.count, rd);
  CloseFile(f);
  assert(rd = result.Count(), 'Unmatch blcoksize read');
end;

function readArray: TArray<integer>;
var f:File; rd:integer;
begin
  assignFile(f, 'c:\development\tensor');
  reset(f, sizeof(integer));
  setLength(result, fileSize(f));
  BlockRead(f, PInteger(result)^, length(result), rd);
  CloseFile(f);
  assert(rd = length(result), 'Unmatch blcoksize read');
end;
}

procedure compareArray(const a, b: TArray<Integer>; const Epsilon:single);
var i:longint;
begin
  assert(high(a)=high(b),'unmatched array length');
  for i:=0 to high(a)-1 do
    assert(abs(a[i]-b[i])<=Epsilon,' Unmatched element at '+intToStr(i))
end;

procedure compareArray(const a, b: PInteger; const N:longint);
var i:longint;
begin
  for i:=0 to N-1 do
    assert(a[i]=b[i],' Unmatched element at '+intToStr(i))
end;

procedure compareArray(const a, b: PSingle; const N: longint; const Epsilon:single);
var i:longint;
begin
  for i:=0 to N-1 do
    assert(abs(a[i]-b[i])<=Epsilon,' Unmatched element at '+intToStr(i))
end;



//procedure __imp_prn(const str: pchar);
//begin
//  printf(str)
//end;

procedure printArray(const src:PSingle; const N:longint);
var i:longint;
begin
  write('[');
  if N>0 then begin
    write(src[0]:1:4);
    for i:=1 to N-1 do
      write(', ', src[i]:1:4)

  end;
  writeln(']')
end;

procedure printArray(const src: PLongint; const N: longint);
var i:longint;
begin
  write('[');
  if N>0 then begin
    write(src[0]);
    for i:=1 to N-1 do
      write(', ', src[i])

  end;
  writeln(']')
end;

procedure printArray(const src: PInt64; const N: longint);
var i:longint;
begin
  write('[');
  if N>0 then begin
    write(src[0]);
    for i:=1 to N-1 do
      write(', ', src[i])

  end;
  writeln(']')
end;

procedure randArray(const N:longint; const dst:PSingle; const Amin:single=-5.0; Amax:Single=5.0);
var i:longint;
begin
  for i:=0 to N-1 do
    dst[i] := amin+random()*(aMax-aMin);
end;

procedure WriteTransposeRec(
  Dim: int64;
  const OutShape: TArray<int64>;
  const OutStrides: TArray<int64>;     { not strictly needed if we compute out linear index directly }
  const InStrides: TArray<int64>;
  const AxisPerm: TArray<byte>;       { out axis k gets in axis AxisPerm[k] }
  const InShape: TArray<int64>;
  var OutIdx: TArray<int64>;
  var InIdx: TArray<int64>;
  const src, dst: PSingle
);
var
  i: int64;
  lastStride, outLinear, inLinear, inLinear1, offet: int64;
begin
  { Iterate all values for this output axis }
  if dim<high(outshape) then begin
    for i := 0 to OutShape[dim]-1 do
      begin
        OutIdx[dim] := i;
        InIdx[AxisPerm[dim]] := i;
        WriteTransposeRec( Dim + 1, OutShape, OutStrides, InStrides, AxisPerm, InShape, OutIdx, InIdx, src, dst);
      end
  end
    else begin
      for i := 0 to OutShape[dim]-1 do
        begin
          OutIdx[dim] := i;
          InIdx[AxisPerm[dim]] := i;
          inLinear := getIndex(InIdx, InStrides);
          outLinear := getIndex(OutIdx, OutStrides);
          dst[outLinear] := src[inLinear];
        end;

      //inLinear  := StridesToLastIndex(InIdx , InStrides);
      //outLinear := StridesToLastIndex(OutIdx, OutStrides);
      //if dim>1 then lastStride := inStrides[dim-1] else lastStride := 1;
      //for i := 0 to OutShape[dim]-1 do
      //  begin
      //    dst[outLinear+i] := src[inLinear + i*lastStride];
      //  end;
    end;
end;

procedure AltPermut(const dst, src: PSingle; const InShape: TArray<int64>; const AxisPerm: TArray<byte>);
var
  Rank, NumElems, k: int64;
  OutShape, InStrides, OutStrides, OutIdx, InIdx: TArray<int64>;
begin
  Rank := Length(AxisPerm);

  { Build output shape: out shape on axis k is in shape on axis AxisPerm[k] }
  SetLength(OutShape, Rank);
  for k := 0 to Rank - 1 do
    OutShape[k] := InShape[AxisPerm[k]];

  NumElems := Product(OutShape);

  { Strides for linearization }
  InStrides := getStrides(InShape);
  OutStrides := getStrides(OutShape);


  { Allocate index arrays }
  SetLength(OutIdx, Rank);
  SetLength(InIdx, Rank);

  { Start recursion to enumerate all output index tuples }
  WriteTransposeRec(
    0,
    OutShape,
    OutStrides,
    InStrides,
    AxisPerm,
    InShape,
    OutIdx,
    InIdx,
    src,
    dst
  );

end;


// GEMM testing
var
  A, B, O, O2 : TMemoryBlock;

var i:IntPtr;

const
  M = 1024;
  N = 1024;
  K = 1024;


initialization
  //SetExceptionMask([exInvalidOp, exPrecision, exUnderflow, exZeroDivide, exOverflow]);
  //for i:=0 to high(TQNNVulkan.VulkanDevices) do
  //  writeln(i, ' : ', TQNNVulkan.VulkanDevices[i].deviceProperties.deviceName);
  //vk := TQNNVulkan.Create(0);

  //SetPrecisionMode(TFPUPrecisionMode.pmDouble);
(*
  setLength(im1, 3*WW*HH);
  setLength(im2, length(im1));
  setlength(om1, 3*ceil(WW*scale)*ceil(HH*scale));
  setlength(om2, length(om1));
  for i := 1 to high(im1) do
    im1[i] := not(im1[i-1]);

  b2s(im1, im2);
  QNNUpSample(pointer(om2), pointer(im2), 1, 3, HH, WW, scale, scale, iNearest);
  s2b(om2, om1);
  //printSixel(pointer(im1), WW, HH, true, false, poCHW);
  printSixel(pointer(om1), ceil(WW*scale), ceil(HH*scale), true, false, poCHW);

  fillchar(om2[0], length(om1)*sizeof(om2[0]), #0);
  b2s(im1, im2);
  QNNUpSample(pointer(om2), pointer(im2), 1, 3, HH, WW, scale, scale, iLinear);
  s2b(om2, om1);
  //printSixel(pointer(im1), WW, HH, true, false, poCHW);
  printSixel(pointer(om1), ceil(WW*scale), ceil(HH*scale), true, false, poCHW);

  fillchar(om2[0], length(om1)*sizeof(om2[0]), #0);
  b2s(im1, im2);
  QNNUpSample(pointer(om2), pointer(im2), 1, 3, HH, WW, scale, scale, iCubic);
  s2b(om2, om1);
  //printSixel(pointer(im1), WW, HH, true, false, poCHW);
  printSixel(pointer(om1), ceil(WW*scale), ceil(HH*scale), true, false, poCHW);
//writeln(cubicInterpolation(-1, 3.3, 2, 0, 0):1:4);
  //writeln(cubicInterpolation(-1, 3.3, 2, 0, 1):1:4);
  //writeln(cubicInterpolation(-1, 3.3, 2, 0, 2):1:4);
  //writeln(cubicInterpolation(-1, 3.3, 2, 0, 3):1:4);
  readln;
*)

  TQNNSingleOPS.cblas_saxpy := TQNNSingleOPS.qaxpyStrided;
  TQNNSingleOPS.cblas_sdot  := TQNNSingleOPS.qdotStrided;
  TQNNSingleOPS.cblas_sscal := TQNNSingleOPS.qscale;
  TQNNSingleOPS.cblas_sgemm := TQNNSingleOPS.qgemm;
  TQNNSingleOPS.cblas_sasum := TQNNSingleOPS.qasum;

  hBLASLib :=0;

  {$if defined(MACOS) or defined(darwin) or defined(USE_STATIC_LINK)}
        TQNNSingleOPS.cblas_sgemm := cblas_sgemm  ;
        TQNNSingleOPS.cblas_saxpy := cblas_saxpy  ;
        TQNNSingleOPS.cblas_sdot  := cblas_sdot   ;
        TQNNSingleOPS.cblas_sasum := cblas_sasum  ;
        TQNNSingleOPS.cblas_sscal := cblas_sscal  ;
        TQNNSingleOPS.isUsingBlas := true;
  {$else}
  hBLASLib := LoadLibrary(blaslib);
  if hBLASLib=0 then
    hBLASLib:=LoadLibrary('lib'+blaslib);
  if hBLASLib=0 then
    hBLASLib:=LoadLibrary('lib'+blaslib+'.0');

  if hBLASLib=0 then
    hBLASLib:=LoadLibrary(blaslib64);
  if hBLASLib=0 then
    hBLASLib:=LoadLibrary('lib'+blaslib64);
  if hBLASLib=0 then
    hBLASLib:=LoadLibrary('lib'+blaslib64+'.0');

  if (hBLASLib>0) then begin
    TQNNSingleOPS.cblas_sgemm   := getProcAddress(hBLASLib, 'cblas_sgemm');
    TQNNSingleOPS.cblas_saxpy   := getProcAddress(hBLASLib, 'cblas_saxpy');
    TQNNSingleOPS.cblas_sdot    := getProcAddress(hBLASLib, 'cblas_sdot' );
    TQNNSingleOPS.cblas_sasum   := getProcAddress(hBLASLib, 'cblas_sasum');
    TQNNSingleOPS.cblas_sscal   := getProcAddress(hBLASLib, 'cblas_sscal');
    TQNNSingleOPS.cblas_sbgemm  := getProcAddress(hBLASLib, 'cblas_sbgemm');
    TQNNSingleOPS.openblas_set_num_threads    :=  getProcAddress(hBLASLib, 'openblas_set_num_threads');
    TQNNSingleOPS.openblas_get_num_threads    :=  getProcAddress(hBLASLib, 'openblas_get_num_threads');
    TQNNSingleOPS.openblas_get_num_procs      :=  getProcAddress(hBLASLib, 'openblas_get_num_procs');
    TQNNSingleOPS.openblas_get_config         :=  getProcAddress(hBLASLib, 'openblas_get_config');
    TQNNSingleOPS.openblas_get_corename       :=  getProcAddress(hBLASLib, 'openblas_get_corename');
  end;
  TQNNSingleOPS.isUsingBlas := true;//hBlaslib<>0;
  if isConsole and (hBLASLIB<>0) then
    writeln('Using [', ansistring(TQNNSingleOPS.openblas_get_config()), ']');
  {$endif}
  randomize;

  {$ifdef TEST_GEMM_CPU}
 //for GEMM tesing
  randomize;
  A := TMemoryBlock.create([M,K], 'A');
  randArray(A.count, A);

  B := TMemoryBlock.create([K,N], 'B');
  randArray(B.count, B);

  O := TMemoryBlock.create([M, N], 'O');
  randArray(O.count, O);

  //gemm_nt_8x8(A, B, O, 10, 10, 100, 100, 100);

  O2 := TMemoryBlock.create([M, N], 'O2');
  //randArray(O2.count, O2);
  TQNNSingleOPS.QNNCopy(O2, O, O.count);

  //set_prn(printf);

  //for i:=0 to 10 do begin
  //  TQNNSingleOPS.cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.5, A, K, B, N, 0, O, N) ;
  //  //vk.sgemm(false, false, M, N, KK, 1.5, A, KK, B, N, 0, O2, N) ;
  //                                                              gemm_nn(M, N, K, 1.5, A, K, B, N, 0, O2, N) ;
  //
  //                 test_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, KK, 1.5, Q, KK, K, N, 0, O2, N, 0 , M) ;
  //end;
  for i:=0 to 10 do begin
    TQNNSingleOPS.cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.5, A, K, B, N, 2, O , N) ;
                    test_gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.5, A, K, B, N, 2, O2, N) ;

  end;
  O.printCompare(O2, false);
  readln;

  randArray(O.count, O);
  TQNNSingleOPS.QNNCopy(O2, O, O.count);
  for i:=0 to 10 do begin
    TQNNSingleOPS.cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.5, A, K, B, K, 2, O , N) ;
                    test_gemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.5, A, K, B, K, 2, O2, N) ;

  end;
  O.printCompare(O2, false);
  readln;

  randArray(O.count, O);
  TQNNSingleOPS.QNNCopy(O2, O, O.count);
  for i:=0 to 10 do begin
    TQNNSingleOPS.cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, M, N, K, 1.5, A, M, B, N, 2, O , N) ;
                    test_gemm(CblasRowMajor, CblasTrans, CblasNoTrans, M, N, K, 1.5, A, M, B, N, 2, O2, N) ;

  end;
  O.printCompare(O2, false);
  readln;
  {$endif}

(*
  randomize;
  //A := [-8.0, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7];//TMemoryBlock.Create([16], 'A');
  //a := TArray<single>([1, 2, 3, 4, 5, 6, 7 ,8, 9, 10, 11, 12, 13, 14 , 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]);
  A := TMemoryBlock.Create([1000], 'A');
  randArray(a.count, A, -55, 55);
  //writeln(TQNNSingleOPS.QNNSumSqr(A.count, A):1:6);
  //writeln(QNNSumSqr_avx2(A.count, A):1:6);
  //
  //B := TMemoryBlock.Create([1000, 1000], 'B');

  O := TMemoryBlock.Create([a.count()], 'O');

  O2 := TMemoryBlock.Create([a.count], 'O2');
  TQNNSingleOPS.QNNCopy(O , A, A.Count);
  TQNNSingleOPS.QNNCopy(O2, A, A.Count);
  O.printStat;
  O2.printStat();

  TQNNSingleOPS.QNNSoftmax(O, O.count);
  sSoftmax_avx2(O2.count, O2);

  //TQNNSingleOPS.QNNCopy(O2, A, A.Count);
  //
  //randArray(B.count, B);
  //

  O.printCompare(O2);
  readln
*)


finalization

  //freeandnil(vk);
  if hBLASLib>0 then begin
    FreeLibrary(hBLASLib);
    TQNNSingleOPS.cblas_sgemm := nil;
    TQNNSingleOPS.cblas_saxpy := nil;
    TQNNSingleOPS.cblas_sdot  := nil;
    TQNNSingleOPS.cblas_sasum := nil;
    TQNNSingleOPS.cblas_sscal := nil;
    TQNNSingleOPS.cblas_sbgemm := nil;
    TQNNSingleOPS.openblas_get_config := nil;
    TQNNSingleOPS.openblas_get_corename := nil;
  end

end.
