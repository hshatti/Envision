//{$apptype console}
unit quicknn_vulkan;

{$ifdef FPC}
  {$PackRecords C}
  {$mode Delphi}
  {$modeswitch advancedrecords}
  {$modeswitch typehelpers}
  {$modeswitch nestedprocvars}
  {$ifdef CPUX64}
    {$asmmode intel}
  {$endif}
{$endif}
{$TYPEINFO ON} // include typeinfo
{$C+} // enable assertions
{$H+}
{$pointermath on}
{$T+}
{$Z4}  // enums ar aligned to 4 bytes to match C API


interface
uses Sysutils, math, TypInfo, nVulkanHelper;

const
  acLINEAR                    = 0 ;
  acLOGISTIC                  = 1 ;
  acRELU                      = 2 ;
  acRELU6                     = 3 ;
  acRELIE                     = 4 ;
  acRAMP                      = 5 ;
  acTANH                      = 6 ;
  acPLSE                      = 7 ;
  acREVLEAKY                  = 8 ;
  acLEAKY                     = 9 ;
  acELU                       = 10;
  acLOGGY                     = 11;
  acSTAIR                     = 12;
  acHARDTAN                   = 13;
  acLHTAN                     = 14;
  acSELU                      = 15;
  acSOFTMAX                   = 16;
  acGELU                      = 17;
  acSWISH                     = 18;
  acMISH                      = 19;
  acHARD_MISH                 = 20;
  acNORM_CHAN                 = 21;
  acNORM_CHAN_SOFTMAX         = 22;
  acNORM_CHAN_SOFTMAX_MAXVAL  = 23;

type
  TQNNOperation = (
        vkopAdd
      , vkopSub
      , vkopMul
      , vkopActivate
      , vkopLinSpace
      , vkopAxpy
      , vkopFill
      , vkopCopy
      , vkopFused_mul_add
      , vkopFused_add_add
      , vkopFused_add_mul
      , vkopFused_scale_bias
      , vkopFused_bias_scale
      , vkopFused_mul_scale
      , vkopFused_bias_mul_scale
      , vkopFused_scale_add
      , vkopFused_bias_add
      , vkopForward_bias
      , vkopMean
      , vkopVariance
      , vkopMean_Var
      , vkopRMS
      , vkopNormalize
      , vkopBatch_Norm
      , vkopGroup_Norm
      , vkopRMS_Norm
      , vkopSoftmax
      , vkopTanh
      , vkopUpsample
      , vkopNorm
      , vkopScale
      , vkopBias
      , vkopIm2Col
      , vkopCompute_RoPE
      , vkopApply_RoPE
      , vkopCompute_RoPE2D
      , vkopApply_RoPE2D
      , vkopCompute_RoPEText
      , vkopGemm_nn
      , vkopGemm_nt
      , vkopGemm_tn
      , vkopGemm_nn_WarpTiling
      , vkopGemm_nt_WarpTiling
      , vkopGemm_tn_WarpTiling
      , vkopAttention
      , vkopFlash_Attention
    );

  { TQNNVulkan }

  TQNNVulkan = class(TVulkanCompute)

    procedure preparePipeline(const op:TQNNOperation);overload;
    procedure dispatchPipeline(const Op: TQNNOperation; const args: TVulkanArgs; const x:longword; const y:longword = 1; const z:longword =1); overload;
{$ifdef TEST}
    procedure sgemm(const tranA, tranB:boolean; M, N, K :longint; const ALPHA :single; const A :PSingle; const lda :longint; const B:PSingle; const ldb :longint; const BETA :single; const C :PSingle; const ldc :longint);
{$endif}
// always raw major
    procedure gemm(const tranA, tranB: boolean; const M, N, K: longint; const ALPHA: single; const A: TVulkanMemory; const lda: longint; const B: TVulkanMemory; const ldb: longint; const BETA: single; const C: TVulkanMemory; const ldc: longint);

    procedure QNNAdd(const dst, a, b: TVulkanMemory; const N:integer);
    procedure QNNAddInplace(const dst, a: TVulkanMemory; const N:integer);   overload;
    procedure QNNMul(const dst, a, b: TVulkanMemory; const N:integer);   overload;
    procedure QNNMulInplace(const dst, a: TVulkanMemory; const N:integer);   overload;
    procedure QNNScale(const dst, src:TVulkanMemory; const aScale:Single; const N:longint);   overload;
    procedure QNNScaleInplace(const dst: TVulkanMemory; const aScale: Single; const N: longint);overload;
    procedure QNNBias(const dst, src:TVulkanMemory; const aBias:Single; const N:longint);overload;
    procedure QNNBiasInplace(const dst:TVulkanMemory; const aBias:Single; const N:longint);overload;
    procedure QNNFusedMulAdd(const dst, src, srcM, srcA:TVulkanMemory; const N:longint);overload;
    procedure QNNFusedAddMul(const dst, src, srcA, srcM:TVulkanMemory; const N:longint);overload;
    procedure QNNFusedScaleBias(const dst, src:TVulkanMemory; const aScale, aBias:Single; const N:longint);overload;
    procedure QNNFusedBiasScale(const dst, src:TVulkanMemory; const aBias, aScale:Single; const N:longint);overload;
    procedure QNNFusedMulScale(const dst, src1, src2:TVulkanMemory; const aScale:Single; const N:longint);overload;
    procedure QNNFusedBiasMulScale(const dst, src, srcM:TVulkanMemory; const aBias, aScale:Single; const N:longint);overload;
    procedure QNNFusedScaleAdd(const dst, src, srcAdd:TVulkanMemory; const aScale:Single; const N:longint); overload;
    procedure QNNFusedBiasAdd(const dst, src, srcA:TVulkanMemory; const aBias:Single; const N:longint); overload;
    //function QNNDot(const a, b:TVulkanMemory; const N:longint):Single;
    procedure QNNAccAdd(const dst, a, b: TVulkanMemory; const N:integer);   overload;
    procedure QNNAccMul(const dst, a, b: TVulkanMemory; const N:integer);   overload;
    procedure QNNForwardBias(const dst, aBias:TVulkanMemory;const N, blockSize:integer; biasSize:integer = 0);// dst[i] = (i div blockSize) % biasSize
    procedure QNNMatMulNN(const C, A, B: TVulkanMemory; const M, K, N:integer);   overload;
    procedure QNNMatMulNT(const C, A, B: TVulkanMemory; const M, K, N:integer);   overload;
    procedure QNNMatMulTN(const C, A, B: TVulkanMemory; const M, K, N:integer);   overload;
    //procedure QNNMatTranspose(const dst, src: TVulkanMemory; const srcRows, srcCols: longint; srcStride:longint=0; dstStride:longint=0);
    procedure QNNLinear(const dst, x, W, B:TVulkanMemory; const seqLen, inDIM, outDIM: integer);
    procedure QNNLinearNoBias(const dst, x, W:TVulkanMemory; const seqLen, inDIM, outDIM: integer);
    //procedure QNNLinearNoBias_BF16(const dst, x:TVulkanMemory; const W: TVulkanMemory; const seqLen, inDIM, outDIM: integer);
    procedure QNNIm2Col(const aChannels, aHeight, aWidth
                     , kernelHeight, kernelWidth
                     , padHeight, padWidth
                     , strideY, strideX
                     , dilationY, dilationX: integer
                     ; const im: TVulkanMemory; const col: TVulkanMemory);
                     //; const imOffset: integer =0 ; const colOffset: integer =0);

    procedure QNNIm2ColStridedBatched(const aChannels, aHeight, aWidth
                     , kernelHeight, kernelWidth, padHeight, padWidth
                     , strideY, strideX, dilationY, dilationX: integer
                     ; const im: TVulkanMemory; const imStride: integer
                     ; const col: TVulkanMemory; const colStride: integer
                     ; const batch:integer);

    procedure QNNConv2d( const dst, src, weights, bias:TVulkanMemory;
                    const in_ch, out_ch, H, W, kH, kW, stride, padding:longint; const batch:longint =1);

    procedure QNNMeansVars(const src, means, vars: TVulkanMemory; const rows, dim: integer; const batch:integer = 1; const isPopulation:boolean = true);
    procedure QNNNorm(const N:longint; const dst, src:TVulkanMemory; const weights:TVulkanMemory; const stride:longint = 1);      overload;
    procedure QNNNormRows(const dst, src, weights: TVulkanMemory; const rows, dim: integer; const isPopulation:boolean = true);

    procedure QNNRMSNorm(const N:longint; const dst, src:TVulkanMemory; const weights:TVulkanMemory; const stride:longint = 1);   overload;
    procedure QNNRMSNormRows(const dst, src, weights:TVulkanMemory; const rows, dim: integer); overload;
    procedure QNNTanh(const dst, src:TVulkanMemory; const N:longint);
    procedure QNNTanhInplace(const dst:TVulkanMemory; const N:longint);

    procedure QNNQKRMSNorm(const Q, K, QWeights, KWeights:TVulkanMemory; const seq, heads, headDim:longint); overload;
    procedure QNNRMSNormSeq(const dst, normWeights:TVulkanMemory; const seq, heads, headDim:longint); overload;

    procedure QNNGroupNorm(const dst, src, gamma, beta : TVulkanMemory; const batch, channels, H, W, num_groups:integer);
    procedure QNNBatchNorm(const dst, src, running_mean, running_var, gamma, beta : TVulkanMemory; const batch, channels, H, W: integer);overload;
    procedure QNNBatchNorm(const dst, src, running_mean, running_var: TVulkanMemory; const batch, channels, H, W: integer); overload;
    procedure QNNMinMax(const N:integer; const src:TVulkanMemory; out outMin, outMax: Single; const argMin: PInteger; const argMax:PInteger = nil; const stride:integer=1);
    function QNNMax(const N:integer; const src:TVulkanMemory; const arg:PInteger = nil; const stride:integer=1):Single;
    function QNNMin(const N:integer; const src:TVulkanMemory; const arg:PInteger = nil; const stride:integer=1):Single;
    function QNNMaxAbs(const N:integer; const src:TVulkanMemory; const stride:integer=1):Single;
    function QNNMinAbs(const N:integer; const src:TVulkanMemory; const stride:integer=1):Single;
    function QNNArgMax(const N:integer; const src:TVulkanMemory; const stride:integer=1):integer;
    function QNNArgMin(const N:integer; const src:TVulkanMemory; const stride:integer=1):integer;
    function QNNSum(const N:integer; const src:TVulkanMemory; const stride:integer=1):Single;
    function QNNSumSqr(const N:integer; const src:TVulkanMemory; const stride:integer=1):Single;
    function QNNSumSqrDiff(const N: integer; const src:TVulkanMemory; const aMean:Single; const stride:integer=1):Single;overload;
    function QNNSqrDistance(const N: integer; const src1, src2:TVulkanMemory; const stride:integer=1):Single;overload;
    function QNNMaxAbsDiff2(const N: integer; const src1, src2: TVulkanMemory; out outSrc1, outSrc2:Single; const stride: integer=1): Single; overload;
    function QNNMaxAbsDiff(const N: integer; const src1, src2: TVulkanMemory; const stride: integer=1): Single; overload;
    function QNNSumAbsDiff(const N: integer; const src1, src2: TVulkanMemory; const stride: integer=1): Single;  overload;
    function QNNSumAbsDiffScalar(const N: integer; const src: TVulkanMemory; const aMean:Single; const stride: integer=1): Single;  overload;
    function QNNMean(const N:integer; const src:TVulkanMemory; const stride:integer=1):Single;
    function QNNVariance(const N:integer; const src:TVulkanMemory; const aMean:Single; const stride:integer=1; const isPopulation:boolean=true):Single;
    procedure QNNActivate(const dst, src:TVulkanMemory; const N, aActivation:integer);
    procedure QNNSigmoidInplace(const x: TVulkanMemory; const N:integer); overload;
    procedure QNNSigmoid(const dst, src: TVulkanMemory; const N:integer); overload;
    procedure QNNSiluInplace(const x:TVulkanMemory; const N:integer);     overload;
    procedure QNNSilu(const dst, src:TVulkanMemory; const N:integer);     overload;
    procedure QNNSiluMul(const gate, up:TVulkanMemory; const N:integer);
    procedure QNNSoftmax(const x: TVulkanMemory; const N: integer); overload;
    procedure QNNSoftmaxRows(const x: TVulkanMemory; const rows, cols: integer; const aTemperature: single = 1.0); overload;
    procedure QNNAttention(const dst, Q, K, V: TVulkanMemory; const batch, heads, seq_q, seq_k, head_dim: longint; const scale: Single);
    procedure QNNFlashAttention(const dst, Q, K, V: TVulkanMemory; const batch, heads, seq_q, seq_k, head_dim: longint; const scale: Single);
    procedure QNNUpSampleNearest(const dst, src: TVulkanMemory; const batch, channels, H, W, scale_h, scale_w: longint);
    procedure QNNUpSample(const dst, src: TVulkanMemory; const batch, channels, H, W:longint; const scale_h, scale_w: Single; const interpolation:longint);
    procedure QNNPatchify(const dst, src: TVulkanMemory; const batch, channels, H, W, patch_size: longint);
    procedure QNNUnpatchify(const dst, src: TVulkanMemory; const batch, channels, H, W, patch_size: longint);
    procedure QNNPermut(const dst, src:TVulkanMemory; const axisPerm:TArray<byte>; const inShape:TArray<int64>; var outShape:TArray<Int64>);
    procedure QNNReduce(const dst, src: TVulkanMemory; const inShape, reduceAxes: TArray<int64>; const reduceOp: longint; const divideByCount: boolean; out outShape: TArray<int64>; const keepDims: boolean = false); overload;
    procedure QNNCopy(const dst, src:TVulkanMemory; const N:integer); overload;
    procedure QNNCopyStrided(const dst:TVulkanMemory; const dstStride:integer; const src:TVulkanMemory; const srcStride: integer; const N:integer); overload;
    procedure QNNFill(const dst:TVulkanMemory; const val:Single; const N:integer; const stride:integer=1);
    procedure QNNlinSpace(const dst:TVulkanMemory; const start, stop:Single; const N:integer; const incEndPoint:boolean = true; const stride:integer=1);
    procedure QNNBroadcast(const dst:TVulkanMemory; const src:TVulkanMemory; const N:integer; const stride:integer=1);
    procedure QNNGatedAdd(const dst, gate, proj:TVulkanMemory; const seq, hidden:integer);
    //procedure QNNComputeRoPE(const dst:TVulkanMemory; const maxSeq, dim:longint; const theta:Single);           overload;
    procedure QNNComputeRoPE(const cosOut,sinOut:TVulkanMemory; const maxSeqLen, headDim:longint; const theta:Single; const stride:longint = 1); overload;
    procedure QNNComputeRoPE2D(const cosDst,sinDst:TVulkanMemory; const patch_h, patch_w, dim:longint; const theta:Single; const offset_t:longint);
    //procedure QNNComputeRoPE2DOffset(const cosDst,sinDst:TVulkanMemory; const patch_h, patch_w, dim:longint; const theta:Single; const offset_t:longint);
    procedure QNNComputeRoPEText(const cosDst, sinDst: TVulkanMemory; const txt_seq, axis_dim: longint; const theta: Single);
    procedure QNNApplyRoPE(const dst, cosIn, sinIn: TVulkanMemory; const seq_len, num_heads, head_dim: longint; const interleaved:boolean = false);        overload;
    procedure QNNApplyRoPE2D(const dst, cosIn, sinIn : TVulkanMemory; const seq_len, num_heads, head_dim{, dim}: longint);
    function QNNTimeStepEmbedding(const t : Single;const dim:integer; const max_period:Single):TVulkanMemory;
    procedure QNNMatTriangularFill(const dim:integer; const dst:TVulkanMemory; const val:Single; const mask:TVulkanMemory); overload;
    procedure QNNMatTriangularFill(const dim:integer; const dst:TVulkanMemory; const val:Single);                           overload;
    procedure QNNMaskFill(const dst, mask: TVulkanMemory; const val:Single; const rows, cols:longint);
    procedure QNNAdaLN(const dst, src, bias, scale:TVulkanMemory; const seq, hidden:longint; const eps:Single = 0.00001);
    procedure QNNLINEAR_BF16_OR_F32(const dst, src:TVulkanMemory; const weight:TVulkanMemory; const weight_bf16:TVulkanMemory; const seq, srcDim, dstDim:integer);inline;

  end;

{$ifdef TEST}
procedure array_gemm_nn(const M,N,K : longword; const ALPHA:single; const A:TArray<nfloat>; const lda:longword; const B:TArray<nfloat>; const ldb:longword; const BETA:single; const C:TArray<nfloat>; const ldc:longword); overload;
procedure array_gemm_tn(const M,N,K : longword; const ALPHA:single; const A:TArray<nfloat>; const lda:longword; const B:TArray<nfloat>; const ldb:longword; const BETA:single; const C:TArray<nfloat>; const ldc:longword); overload;
procedure array_gemm_nt(const M,N,K : longword; const ALPHA:single; const A:TArray<nfloat>; const lda:longword; const B:TArray<nfloat>; const ldb:longword; const BETA:single; const C:TArray<nfloat>; const ldc:longword); overload;
{$endif}

implementation
uses quicknncpu, nChrono;

function ceil(const a, b: longint):longint;overload;
begin
  result := (1 + (a-1) div b)*b
end;

{ TQNNVulkan }

procedure TQNNVulkan.preparePipeline(const op: TQNNOperation);
begin
  // todo Embed SPIRV files
  preparePipeline(longint(op), loadShader('../../../src/vulkan/spv/'+copy(LowerCase(getEnumName(TypeInfo(TQNNOperation), ord(op))), 5) + '.comp.float.spv'));
end;

procedure TQNNVulkan.dispatchPipeline(const Op: TQNNOperation;
  const args: TVulkanArgs; const x: longword; const y: longword;
  const z: longword);
begin
  dispatchPipeline(TKernelHandle(op), args, x, y, z);
end;

{$ifdef TEST}
procedure TQNNVulkan.sgemm(const tranA, tranB: boolean; M, N, K: longint;
  const ALPHA: single; const A: PSingle; const lda: longint; const B: PSingle;
  const ldb: longint; const BETA: single; const C: PSingle; const ldc: longint);
const
  BN = 128;
  BM = 128;
  WORKGROUP_SIZE_X = 8 ; // 128;
  WORKGROUP_SIZE_Y = 8; //1;
  WORKGROUP_SIZE_Z = 1;
var aSize, bSize,cSize : int64;
    vkA, vkB, vkC : TVulkanMemory;

begin
  assert(not tranA , 'TVulknCompte.sgemm : not implemrnted with the current arguments!');

  if tranA then begin
    aSize := K*lda*sizeof(single);
    //if vkA.size < aSize then
    begin
      if vkA.size > 0 then
        Self.freeMemory(vkA);
      vkA := createStorageMemory(aSize);
    end
  end else begin
    aSize := M*lda*sizeof(single);
    //if vkA.size < aSize then
    begin
      if vkA.size > 0 then
        Self.freeMemory(vkA);
      vkA := createStorageMemory(aSize);
    end;
  end;

  if tranB then begin
    bSize := N*ldb*sizeof(single);
    //if vkB.size <bSize then
    begin
      if vkB.size > 0 then
        Self.freeMemory(vkB);
      vkB := createStorageMemory(bSize);
    end
  end else begin
    bSize :=  K*ldb*sizeof(single);
    //if vkB.size < bSize then
    begin
      if vkB.size > 0 then
        Self.freeMemory(vkB);
      vkB := createStorageMemory(bSize);
    end;
  end;

  cSize := M*ldc*sizeof(single);
  //if vkC.size < cSize then
  begin
    if vkC.size > 0 then
      Self.freeMemory(vkC);
    vkC := createStorageMemory(cSize);
  end;




  pushToDevice(A, vkA);
  pushToDevice(B, vkB);
  pushToDevice(C, vkC);

  beginCommadBuffer;

  if (not tranA) and (not tranB) then begin
    if (high(vulkanPipelines)<ord(vkopGemm_nn)) or not assigned(vulkanPipelines[ord(vkopGemm_nn)].pipeline) then
      preparePipeline(vkopGemm_nn);
    //dispatchPipeline(vkopGemm_nn_WrapTiling, [M, N, K, ALPHA, vkA.buffer, 0, lda, vkB.buffer, 0, ldb, BETA, vkC.buffer, 0, ldc],
    //                               CEIL_DIV(N, BN), CEIL_DIV(M, BM)
    //                    )
    dispatchPipeline(vkopGemm_nn, [M, N, K, 1.0, vkA.buffer, 0, lda, vkB.buffer, 0, ldb, 0.0, vkC.buffer, 0, ldc],
                                   (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
                                   (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y,
                                   1 //(K+WORKGROUP_SIZE_Z-1) div WORKGROUP_SIZE_Z
                        )
  end
  else if (not tranA) and tranB then begin
    if (high(vulkanPipelines)<ord(vkopGemm_nt)) or not assigned(vulkanPipelines[ord(vkopGemm_nt)].pipeline) then
      preparePipeline(vkopGemm_nt);
    //dispatchPipeline(vkopGemm_nt_WrapTiling, [M, N, K, ALPHA, vkA.buffer, 0, lda, vkB.buffer, 0, ldb, BETA, vkC.buffer, 0, ldc],
    //                               CEIL_DIV(N, BN), CEIL_DIV(M, BM)
    //                    );
    dispatchPipeline(vkopGemm_nt, [M, N, K, ALPHA, vkA.buffer, 0, lda, vkB.buffer, 0, ldb, BETA, vkC.buffer, 0, ldc],
                                   (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
                                   (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y
                    );
  end;
  if CommandBufferStarted then begin
    endCommandBuffer;
    finish
  end;
  pullFromDevice(C, vkC, cSize);

end;

{$endif}

procedure TQNNVulkan.gemm(const tranA, tranB: boolean; const M, N, K: longint; const ALPHA: single; const A: TVulkanMemory; const lda: longint; const B: TVulkanMemory; const ldb: longint; const BETA: single; const C: TVulkanMemory; const ldc: longint);
const
  BN = 128;
  BM = 128;

  // naive gemm
  WORKGROUP_SIZE_X = 64; // 128;
  WORKGROUP_SIZE_Y = 128; //1;
  WORKGROUP_SIZE_Z = 1;

begin
  assert(not tranA , 'TVulknCompte.sgemm : not implemrnted with the current arguments!');


  //if not(
  //    (high(vulkanPipelines) > max(longint(opGemm_nn_WrapTiling), longint(opGemm_nt))) and
  //    assigned(vulkanPipelines[longint(opGemm_nn_WrapTiling)].pipeline) and
  //    assigned(vulkanPipelines[longint(opGemm_nt_WrapTiling)].pipeline)
  //  ) then begin
  //    preparePipeline(opGemm_nn_WrapTiling);
  //    preparePipeline(opGemm_nn);
  //    preparePipeline(opGemm_nt_WrapTiling);
  //end;


  if (not tranA) and (not tranB) then begin
    if (high(vulkanPipelines)<ord(vkopGemm_nn_WarpTiling)) or not assigned(vulkanPipelines[ord(vkopGemm_nn_WarpTiling)].pipeline) then
      preparePipeline(vkopGemm_nn_WarpTiling);
    if not CommandBufferStarted then beginCommadBuffer;
    dispatchPipeline(vkopGemm_nn_WarpTiling,
    [M, N, K, ALPHA, A.buffer, A.offset, lda, B.buffer, B.offset, ldb, BETA, C.buffer, C.offset, ldc],
                                   CEIL_DIV(N, BN), CEIL_DIV(M, BM)
                        )
    //dispatchPipeline(vkopGemm_nn, [M, N, K, ALPHA, A.buffer, A.offset, lda, B.buffer, B.offset, ldb, BETA, C.buffer, C.offset, ldc],
    //                               (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
    //                               (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y,
    //                               (K + WORKGROUP_SIZE_Z-1) div WORKGROUP_SIZE_Z
    //                    );
  end
  else if (not tranA) and tranB then begin
    if (high(vulkanPipelines)<ord(vkopGemm_nt)) or not assigned(vulkanPipelines[ord(vkopGemm_nt)].pipeline) then
      preparePipeline(vkopGemm_nt);
    if not CommandBufferStarted then beginCommadBuffer;
    //dispatchPipeline(opGemm_nt_WrapTiling, [M, N, K, ALPHA, A.buffer, offsetA, lda, B.buffer, offsetB, ldb, BETA, C.buffer, offsetC, ldc],
    //                               CEIL_DIV(N, BN), CEIL_DIV(M, BM)
    //                    );
    dispatchPipeline(vkopGemm_nt, [M, N, K, ALPHA, A.buffer, A.offset, lda, B.buffer, B.offset, ldb, BETA, C.buffer, C.offset, ldc],
                                   (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
                                   (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y,
                                   (K + WORKGROUP_SIZE_Z-1) div WORKGROUP_SIZE_Z
                      );
  end else if tranA and (not tranB) then begin
    if (high(vulkanPipelines)<ord(vkopGemm_tn)) or not assigned(vulkanPipelines[ord(vkopGemm_tn)].pipeline) then
      preparePipeline(vkopGemm_tn);
    if not CommandBufferStarted then beginCommadBuffer;
    //dispatchPipeline(opGemm_tn_WrapTiling, [M, N, K, ALPHA, A.buffer, offsetA, lda, B.buffer, offsetB, ldb, BETA, C.buffer, offsetC, ldc],
    //                               CEIL_DIV(N, BN), CEIL_DIV(M, BM)
    //                    );
    dispatchPipeline(vkopGemm_tn, [M, N, K, ALPHA, A.buffer, A.offset, lda, B.buffer, B.offset, ldb, BETA, C.buffer, C.offset, ldc],
                                   (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
                                   (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y,
                                   (K + WORKGROUP_SIZE_Z-1) div WORKGROUP_SIZE_Z
                      );
  end;

end;

const LOCAL_WG_SIZE =$200;

procedure TQNNVulkan.QNNAdd(const dst, a, b: TVulkanMemory; const N: integer);
const op = vkopAdd;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [a, b, dst, N, a.offset, 1, b.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))

end;

procedure TQNNVulkan.QNNAddInplace(const dst, a: TVulkanMemory; const N: integer);
const op = vkopAdd;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [a, dst, dst, N, a.offset, 1, dst.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNMul(const dst, a, b: TVulkanMemory; const N: integer);
const op = vkopMul;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [a, b, dst, N, a.offset, 1, b.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNMulInplace(const dst, a: TVulkanMemory; const N: integer);
const op = vkopMul;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [a, dst, dst, N, a.offset, 1, dst.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNScale(const dst, src: TVulkanMemory; const aScale: Single;
  const N: longint);
const op = vkopScale;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, dst, N, dst.offset, 1, aScale], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNScaleInplace(const dst: TVulkanMemory; const aScale: Single;
  const N: longint);
const op = vkopScale;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, dst, N, dst.offset, 1, aScale], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNBias(const dst, src: TVulkanMemory; const aBias: Single;
  const N: longint);
const op = vkopBias;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, dst, N, dst.offset, 1, aBias], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNBiasInplace(const dst: TVulkanMemory; const aBias: Single;
  const N: longint);
const op = vkopBias;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, dst, N, dst.offset, 1, aBias], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedMulAdd(const dst, src, srcM, srcA: TVulkanMemory;
  const N: longint);
const op = vkopFused_mul_add;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, srcM, srcA, dst, N, src.offset, 1, srcM.offset, 1, srcA.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedAddMul(const dst, src, srcA, srcM: TVulkanMemory;
  const N: longint);
const op = vkopFused_add_mul;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, srcA, srcM, dst, N, src.offset, 1, srcA.offset, 1, srcM.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedScaleBias(const dst, src: TVulkanMemory; const aScale,
  aBias: Single; const N: longint);
const op = vkopFused_scale_bias;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, dst, N, src.offset, dst.offset, aScale, aBias], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedBiasScale(const dst, src: TVulkanMemory; const aBias,
  aScale: Single; const N: longint);
const op = vkopFused_bias_scale;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, dst, N, src.offset, dst.offset, aBias, aScale], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedMulScale(const dst, src1, src2: TVulkanMemory;
  const aScale: Single; const N: longint);
const op = vkopFused_mul_scale;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src1, src2, dst, N, src1.offset, 1, src2.offset, 1, dst.offset, 1, aScale], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedBiasMulScale(const dst, src, srcM: TVulkanMemory;
  const aBias, aScale: Single; const N: longint);
const op = vkopFused_bias_mul_scale;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, srcM, dst, N, src.offset, 1, srcM.offset, 1, dst.offset, 1, aBias, aScale], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedScaleAdd(const dst, src, srcAdd: TVulkanMemory;
  const aScale: Single; const N: longint);
const op = vkopFused_scale_add;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, srcAdd, dst, N, src.offset, 1, srcAdd.offset, 1, dst.offset, 1, aScale], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNFusedBiasAdd(const dst, src, srcA: TVulkanMemory;
  const aBias: Single; const N: longint);
const op = vkopFused_bias_add;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, srcA, dst, N, src.offset, 1, srcA.offset, 1, dst.offset, 1, aBias], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

//function TQNNVulkan.QNNDot(const a, b: TVulkanMemory; const N: longint): Single;
//begin
//  assert(false, 'QNNDot : not implemented!');
//end;

procedure TQNNVulkan.QNNAccAdd(const dst, a, b: TVulkanMemory; const N: integer);
const op = vkopFused_add_add;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [a, b, dst, dst, N, a.offset, 1, b.offset, 1, dst.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNAccMul(const dst, a, b: TVulkanMemory; const N: integer);
const op = vkopFused_mul_add;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [a, b, dst, dst, N, a.offset, 1, b.offset, 1, dst.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNForwardBias(const dst, aBias: TVulkanMemory; const N,
  blockSize: integer; biasSize: integer);
const op = vkopForward_bias;
begin
  if biasSize=0 then biasSize := N div blockSize;
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;
  dispatchPipeline(op, [dst, aBias, N, biasSize, blockSize, dst.offset, aBias.offset], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNMatMulNN(const C, A, B: TVulkanMemory; const M, K,
  N: integer);
const
  op = vkopGemm_nn;
  WORKGROUP_SIZE_X = 8;
  WORKGROUP_SIZE_Y = 8;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [M, N, K, 1.0, A, A.offset, K, B, B.offset, N, 0.0, C, C.offset, M],
    (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
    (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y
  )
end;

procedure TQNNVulkan.QNNMatMulNT(const C, A, B: TVulkanMemory; const M, K, N: integer);
const
  op = vkopGemm_nt;
  WORKGROUP_SIZE_X = 8;
  WORKGROUP_SIZE_Y = 8;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [M, N, K, 1.0, A, A.offset, K, B, B.offset, K, 0.0, C, C.offset, M],
    (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
    (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y
  )
end;

procedure TQNNVulkan.QNNMatMulTN(const C, A, B: TVulkanMemory; const M, K,
  N: integer);
const
  op = vkopGemm_tn;
  WORKGROUP_SIZE_X = 8;
  WORKGROUP_SIZE_Y = 8;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [M, N, K, 1.0, A, A.offset, M, B, B.offset, N, 0.0, C, C.offset, M],
    (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
    (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y
  )
end;

//procedure TQNNVulkan.QNNMatTranspose(const dst, src: TVulkanMemory; const srcRows,
//  srcCols: longint; srcStride: longint; dstStride: longint);
//begin
//
//end;

procedure TQNNVulkan.QNNLinear(const dst, x, W, B: TVulkanMemory; const seqLen,
  inDIM, outDIM: integer);
var i:longint;
begin
  gemm(false, true,
              seqLen, outDIM, inDIM,
              1.0, x, inDIM, W, inDIM,
              0.0, dst, outDIM);

  (* Add bias if present *)
  if assigned(b.buffer) then
    QNNForwardBias(dst, B, seqLen*outDIM, 1, outDIM);
    //for i := 0 to seqLen-1 do
    //   QNNAddInplace(dst + i*outDIM, B, outDIM)
end;

procedure TQNNVulkan.QNNLinearNoBias(const dst, x, W: TVulkanMemory; const seqLen,
  inDIM, outDIM: integer);
begin
  gemm(false, true,
              seqLen, outDIM, inDIM,
              1.0, x, inDIM, W, inDIM,
              0.0, dst, outDIM);
end;

//procedure TQNNVulkan.QNNLinearNoBias_BF16(const dst, x: TVulkanMemory;
//  const W: TVulkanMemory; const seqLen, inDIM, outDIM: integer);
//begin
//
//end;

procedure TQNNVulkan.QNNIm2Col(const aChannels, aHeight, aWidth, kernelHeight,
  kernelWidth, padHeight, padWidth, strideY, strideX, dilationY,
  dilationX: integer; const im: TVulkanMemory; const col: TVulkanMemory);
const
  op = vkopIm2Col;
  WORKGROUP_SIZE_X = 16;
  WORKGROUP_SIZE_Y = 16;
var
  N, size_h, padding_h, col_h, padding_w, size_w, col_w, ceiled_w, ceiled_h:longint;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  size_h      := aHeight + 2 * padHeight;
  padding_h   := dilationY * (kernelHeight - 1) + 1;
  if size_h >= padding_h then
    col_h       := (size_h - padding_h) div strideY + 1
  else
    col_h       := 1;
  size_w      := aWidth + 2 * padWidth;
  padding_w   := dilationX * (kernelWidth - 1) + 1;
  if size_w >= padding_w then
    col_w       := (size_w - padding_w) div strideX + 1
  else
    col_w       := 1;
  ceiled_w    := Ceil(col_w, WORKGROUP_SIZE_X);
  ceiled_h    := Ceil(col_h, WORKGROUP_SIZE_Y);
  //N           := col_h * aChannels;
  N := ceiled_h * aChannels;

  dispatchPipeline(op,
  [im, col, aHeight, aWidth, aChannels
  , col_h, col_w
  , kernelHeight, kernelWidth
  , padHeight, padWidth
  , strideY, strideX
  , dilationY, dilationX, 0{0 = correlation, 1 = convolution(revesed)}, im.offset, col.offset],
    (ceiled_w + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
    (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y
  )

end;

procedure TQNNVulkan.QNNIm2ColStridedBatched(const aChannels, aHeight, aWidth,
  kernelHeight, kernelWidth, padHeight, padWidth, strideY, strideX, dilationY,
  dilationX: integer; const im: TVulkanMemory; const imStride: integer;
  const col: TVulkanMemory; const colStride: integer; const batch: integer);
var
  b: Integer;
begin
  for b:=0 to batch-1 do
    QNNIm2Col(
      aChannels, aHeight, aWidth,
      kernelHeight, kernelWidth, padHeight, padWidth,
      strideY, strideX, dilationY, dilationX,
      im + b*imStride,
      col + b*colStride);
end;

procedure TQNNVulkan.QNNConv2d(const dst, src, weights, bias: TVulkanMemory;
  const in_ch, out_ch, H, W, kH, kW, stride, padding: longint;
  const batch: longint);
var
  outW, outH, kSize, imColSize, filters, outImgSize
  , k, inVolume, b, c, strideA, strideB, strideC: integer;

  col_size, {max_col_size, }tile_col_size, row_size: IntPtr;
  col: TVulkanMemory;
  col_ptr, in_b, out_b, out_tile, out_ch_ptr: TVulkanMemory;
  tile_rows, tile_start, tile_end, tile_h, tile_pixels,
    col_row, ic, kernel_row, kernel_col, oh, ow, ih, iw, {col_idx, }oc, i, outSpatial,
    input_col: longint;
  b_val: single;

begin
  outH := (H + 2 * padding - kH) div stride + 1;
  outW := (W + 2 * padding - kW) div stride + 1;
  outSpatial := outH*outW;
  col_size := in_ch * kH * kW * outH * outW;

  tile_rows := outH;
  //{$ifdef CONV_TILE}
  //if col_size > MAX_COL_SIZE then
  //    begin
  //        row_size := in_ch * kH * kW * outW;
  //        tile_rows := MAX_COL_SIZE div row_size;
  //        if tile_rows < 1 then
  //            tile_rows := 1
  //    end;
  //tile_col_size := in_ch * kH * kW * tile_rows * outW;
  //{$endif}
  if KH*KW<>1 then
     col := createStorageMemory(in_ch*kH*kW*tile_rows*outW*sizeof(single));
  for b := 0 to batch -1 do begin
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
      if KH*KW=1 then // if pointwise conv
        col := in_b // [in_ch, kH, kW, tile_rows, outW])
      else begin
        QNNIm2Col(in_ch, H, W, KH, KW, padding, padding, stride, stride, 1, 1, in_b, col);
        dispatchBarrier();
      end;
      K := in_ch * kH * kW;
      out_tile := out_b+tile_start * outW;
      gemm(false, false, out_ch, tile_pixels, K, 1.0, weights, K, col, tile_pixels, 0.0, out_tile, outH * outW);
      inc(tile_start, tile_rows)
    end;
    if assigned(bias.buffer) then begin
      dispatchBarrier();
      QNNForwardBias(out_b, bias, out_ch*outSpatial, outSpatial);
    end;
  end;
  //if assigned(col.buffer) then freeMemory(col);
end;

procedure TQNNVulkan.QNNMeansVars(const src, means, vars: TVulkanMemory;
  const rows, dim: integer; const batch: integer; const isPopulation: boolean);
const
  op = vkopMean_Var;
begin

  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, means, vars, rows, dim, batch, longint(isPopulation), src.offset, means.offset], rows)

end;

procedure TQNNVulkan.QNNNorm(const N: longint; const dst, src: TVulkanMemory;
  const weights: TVulkanMemory; const stride: longint);
begin
  assert(false, 'TQNNVulkan.QNNNorm is Not Implemented, use QNNNormRows instead');
end;

procedure TQNNVulkan.QNNNormRows(const dst, src, weights: TVulkanMemory;
  const rows, dim: integer; const isPopulation: boolean);
const
  op = vkOpNormalize;
  batch = 1;
begin

  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, dst, weights, rows, dim, batch, longint(isPopulation), longint(weights.size>0), src.offset, dst.offset], rows)

end;

procedure TQNNVulkan.QNNRMSNorm(const N: longint; const dst,
  src: TVulkanMemory; const weights: TVulkanMemory; const stride: longint);
begin
  assert(false, 'TQNNVulkan.QNNRMSNorm is Not Implemented, use QNNRMSNormRows instead');
end;

procedure TQNNVulkan.QNNRMSNormRows(const dst, src, weights: TVulkanMemory;
  const rows, dim: integer);
const
  op = vkOpRMS_Norm;
  batch = 1;
begin

  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [src, dst, weights, rows, dim, batch, longint(weights.size>0), src.offset, dst.offset], rows)
end;

procedure TQNNVulkan.QNNTanh(const dst, src: TVulkanMemory; const N: longint);
const
  op = vkopTanh;
begin

  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, src, N, dst.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNTanhInplace(const dst: TVulkanMemory; const N: longint);
const
  op = vkopTanh;
begin

  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, dst, N, dst.offset, 1, dst.offset, 1], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNQKRMSNorm(const Q, K, QWeights, KWeights: TVulkanMemory;
  const seq, heads, headDim: longint);
begin
  QNNNormRows(Q, Q, QWeights, seq*heads, headDim);
  QNNNormRows(K, K, KWeights, seq*heads, headDim);
end;

procedure TQNNVulkan.QNNRMSNormSeq(const dst, normWeights: TVulkanMemory; const seq,
  heads, headDim: longint);
begin
  QNNNormRows(dst, dst, normWeights, seq*heads, headDim);
end;

procedure TQNNVulkan.QNNGroupNorm(const dst, src, gamma, beta: TVulkanMemory;
  const batch, channels, H, W, num_groups: integer);
const
  op = vkopGroup_Norm;   // was: vkopGroupNorm (renamed so the SPIR-V filename matches group_norm.comp -> spv\group_norm.comp.float.spv, same convention as vkopMean_Var / vkopRMS_Norm)
var spatial:longint;
begin

  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;
  spatial := H*W;
  // was: dispatchPipeline(op, [dst, src, channels, num_groups, spatial, longint(1), src.offset, dst.offset], batch*channels)
  dispatchPipeline(op, [src, dst, gamma, beta, channels, num_groups, spatial, batch, src.offset, dst.offset], batch*num_groups)
end;

procedure TQNNVulkan.QNNBatchNorm(const dst, src, running_mean, running_var,
  gamma, beta: TVulkanMemory; const batch, channels, H, W: integer);
const
  op = vkopBatch_Norm;   // NEW (stub had no body at all)
var spatial, N : longint;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;
  spatial := H*W;
  N := batch*channels*spatial;
  dispatchPipeline(op, [src, dst, running_mean, running_var, gamma, beta, N, channels, spatial, longint(gamma.size>0), longint(beta.size>0), src.offset, dst.offset], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNBatchNorm(const dst, src, running_mean, running_var: TVulkanMemory;
  const batch, channels, H, W: integer);
const
  op = vkopBatch_Norm;   // NEW procedure (no gamma/beta variant)
var spatial, N : longint;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;
  spatial := H*W;
  N := batch*channels*spatial;
  // flags = 0 : the shader never reads bindings 4/5, but they must still be VALID buffers - running_mean/running_var are bound there as dummies on purpose
  dispatchPipeline(op, [src, dst, running_mean, running_var, running_mean, running_var, N, channels, spatial, longint(0), longint(0), src.offset, dst.offset], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNMinMax(const N: integer; const src: TVulkanMemory; out
  outMin, outMax: Single; const argMin: PInteger; const argMax: PInteger;
  const stride: integer);
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNMax(const N: integer; const src: TVulkanMemory;
  const arg: PInteger; const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNMin(const N: integer; const src: TVulkanMemory;
  const arg: PInteger; const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNMaxAbs(const N: integer; const src: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNMinAbs(const N: integer; const src: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNArgMax(const N: integer; const src: TVulkanMemory;
  const stride: integer): integer;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNArgMin(const N: integer; const src: TVulkanMemory;
  const stride: integer): integer;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNSum(const N: integer; const src: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNSumSqr(const N: integer; const src: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNSumSqrDiff(const N: integer; const src: TVulkanMemory;
  const aMean: Single; const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNSqrDistance(const N: integer; const src1, src2: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNMaxAbsDiff2(const N: integer; const src1, src2: TVulkanMemory;
  out outSrc1, outSrc2: Single; const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNMaxAbsDiff(const N: integer; const src1, src2: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNSumAbsDiff(const N: integer; const src1, src2: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNSumAbsDiffScalar(const N: integer; const src: TVulkanMemory;
  const aMean: Single; const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNMean(const N: integer; const src: TVulkanMemory;
  const stride: integer): Single;
begin
  OP_IMPL_FAIL;
end;

function TQNNVulkan.QNNVariance(const N: integer; const src: TVulkanMemory;
  const aMean: Single; const stride: integer; const isPopulation: boolean
  ): Single;
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNActivate(const dst, src: TVulkanMemory; const N,
  aActivation: integer);
const
  op = vkopActivate;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, src, N, src.offset, dst.offset, aActivation], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNSigmoidInplace(const x: TVulkanMemory; const N: integer);
const
  op = vkopActivate;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [x, x, N, x.offset, x.offset, longint(acLOGISTIC)], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNAttention(const dst, Q, K, V: TVulkanMemory; const batch, heads, seq_q, seq_k, head_dim: longint; const scale: Single);
begin
  // todo implement a regular attention
  QNNFlashAttention(dst, Q, K, V, batch, heads, seq_q, seq_k, head_dim, scale);
end;

procedure TQNNVulkan.QNNSigmoid(const dst, src: TVulkanMemory; const N: integer);
const
  op = vkopActivate;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, src, N, src.offset, dst.offset, longint(acLOGISTIC)], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNSiluInplace(const x: TVulkanMemory; const N: integer);
const
  op = vkopActivate;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [x, x, N, x.offset, x.offset, longint(acSWISH)], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNSilu(const dst, src: TVulkanMemory; const N: integer);
const
  op = vkopActivate;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, src, N, src.offset, dst.offset, longint(acSWISH)], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNSiluMul(const gate, up: TVulkanMemory; const N: integer);
begin
  // todo build a seperate kerenel
  QNNSiluInplace(gate, N);
  dispatchBarrier();
  QNNMulInplace(gate, up, N);
end;

procedure TQNNVulkan.QNNSoftmax(const x: TVulkanMemory; const N: integer);
begin
  OP_IMPL_FAIL();
end;

procedure TQNNVulkan.QNNSoftmaxRows(const x: TVulkanMemory; const rows,
  cols: integer; const aTemperature: single);
const op = vkopSoftmax;
begin
  assert(aTemperature>0, 'TQNNVulkan.QNNSoftmaxRows : aTemperature must be greater than zero');
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [x, x, cols, aTemperature, x.offset, x.offset], rows)
end;

procedure TQNNVulkan.QNNFlashAttention(const dst, Q, K, V: TVulkanMemory; const batch, heads, seq_q, seq_k, head_dim: longint; const scale: Single);
const
  op = vkopFlash_Attention;   // NEW (the stub was empty)
  TQ = 32;              // must match the TQ tile in attention.comp
begin

  assert(head_dim <= 256, 'TQNNVulkan.QNNFlashAttention : head_dim must be <= 256 for the current kernel');   // was: assert((head_dim <= 128) and (head_dim mod 16 = 0), 'TQNNVulkan.QNNAttention : head_dim must be a multiple of 16 and <= 128 for the current kernel')

  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [Q, K, V, dst, seq_q, seq_k, head_dim, heads, Q.offset, K.offset, V.offset, dst.offset, scale], CEIL_DIV(seq_q, TQ), batch*heads)
end;

procedure TQNNVulkan.QNNUpSampleNearest(const dst, src: TVulkanMemory; const batch,
  channels, H, W, scale_h, scale_w: longint);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNUpSample(const dst, src: TVulkanMemory; const batch,
  channels, H, W: longint; const scale_h, scale_w: Single;
  const interpolation: longint);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNPatchify(const dst, src: TVulkanMemory; const batch,
  channels, H, W, patch_size: longint);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNUnpatchify(const dst, src: TVulkanMemory; const batch,
  channels, H, W, patch_size: longint);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNPermut(const dst, src: TVulkanMemory; const axisPerm: TArray<
  byte>; const inShape: TArray<int64>; var outShape: TArray<Int64>);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNReduce(const dst, src: TVulkanMemory; const inShape,
  reduceAxes: TArray<int64>; const reduceOp: longint;
  const divideByCount: boolean; out outShape: TArray<int64>;
  const keepDims: boolean);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNCopy(const dst, src: TVulkanMemory; const N: integer);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNCopyStrided(const dst: TVulkanMemory;
  const dstStride: integer; const src: TVulkanMemory; const srcStride: integer;
  const N: integer);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNFill(const dst: TVulkanMemory; const val: Single;
  const N: integer; const stride: integer);
begin
  QNNlinSpace(dst, val, val, N, false, stride);
end;

procedure TQNNVulkan.QNNlinSpace(const dst: TVulkanMemory; const start,
  stop: Single; const N: integer; const incEndPoint: boolean;
  const stride: integer);
const
  op = vkopLinSpace;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, start, stop, N, longint(incEndPoint), stride, dst.offset], CEIL_DIV(N, LOCAL_WG_SIZE))
end;

procedure TQNNVulkan.QNNBroadcast(const dst: TVulkanMemory;
  const src: TVulkanMemory; const N: integer; const stride: integer);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNGatedAdd(const dst, gate, proj: TVulkanMemory; const seq,
  hidden: integer);
var i:longint;
begin
  // todo create a seperate kernel
  for i:=0 to seq-1 do
    QNNAccMul(dst + i*hidden, gate, proj + i*hidden, hidden);
end;

{
procedure TQNNVulkan.QNNComputeRoPE(const dst: TVulkanMemory; const maxSeq,
  dim: longint; const theta: Single);
begin
  OP_IMPL_FAIL;
end;
}

procedure TQNNVulkan.QNNComputeRoPE(const cosOut, sinOut: TVulkanMemory;
  const maxSeqLen, headDim: longint; const theta: Single; const stride: longint);
const op = vkopCompute_RoPE;
begin
  OP_IMPL_FAIL();
end;

procedure TQNNVulkan.QNNComputeRoPE2D(const cosDst, sinDst: TVulkanMemory;
  const patch_h, patch_w, dim: longint; const theta: Single;
  const offset_t: longint);
const op = vkopCompute_RoPE2D;
begin
  OP_IMPL_FAIL();
end;

{
procedure TQNNVulkan.QNNComputeRoPE2DOffset(const cosDst, sinDst: TVulkanMemory;
  const patch_h, patch_w, dim: longint; const theta: Single;
  const offset_t: longint);
begin
  OP_IMPL_FAIL;
end;
}

procedure TQNNVulkan.QNNComputeRoPEText(const cosDst, sinDst: TVulkanMemory;
  const txt_seq, axis_dim: longint; const theta: Single);
const op = vkopCompute_RoPEText;
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNApplyRoPE(const dst, cosIn, sinIn: TVulkanMemory;
  const seq_len, num_heads, head_dim: longint; const interleaved: boolean);
const op = vkopApply_RoPE;
      LOCAL_SIZE_X= $10;
      LOCAL_SIZE_Y= $20;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
    preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, cosIn, sinIn, seq_len, num_heads, head_dim, dst.offset, longint(interleaved)], CEIL_DIV(seq_len*num_heads, LOCAL_SIZE_X), CEIL_DIV(head_dim div 2, LOCAL_SIZE_y))
end;

procedure TQNNVulkan.QNNApplyRoPE2D(const dst, cosIn, sinIn: TVulkanMemory;
  const seq_len, num_heads, head_dim: longint);
const op = vkopApply_RoPE2D;
  LOCAL_SIZE_X= $10;
  LOCAL_SIZE_Y= $20;
begin
  if (high(vulkanPipelines)<ord(op)) or not assigned(vulkanPipelines[ord(op)].pipeline) then
  preparePipeline(op);

  if not CommandBufferStarted then beginCommadBuffer;

  dispatchPipeline(op, [dst, cosIn, sinIn, seq_len, num_heads, head_dim, dst.offset], CEIL_DIV(seq_len*num_heads, LOCAL_SIZE_X), CEIL_DIV(head_dim div 2, LOCAL_SIZE_y))
end;

function TQNNVulkan.QNNTimeStepEmbedding(const t: Single; const dim: integer;
  const max_period: Single): TVulkanMemory;
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNMatTriangularFill(const dim: integer;
  const dst: TVulkanMemory; const val: Single; const mask: TVulkanMemory);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNMatTriangularFill(const dim: integer;
  const dst: TVulkanMemory; const val: Single);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNMaskFill(const dst, mask: TVulkanMemory;
  const val: Single; const rows, cols: longint);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNAdaLN(const dst, src, bias, scale: TVulkanMemory; const seq,
  hidden: longint; const eps: Single);
begin
  OP_IMPL_FAIL;
end;

procedure TQNNVulkan.QNNLINEAR_BF16_OR_F32(const dst, src: TVulkanMemory;
  const weight: TVulkanMemory; const weight_bf16: TVulkanMemory; const seq,
  srcDim, dstDim: integer);
begin
  OP_IMPL_FAIL;
end;

{$define TEST}
{$ifdef TEST}

{$T+}
procedure array_gemm_nn(const M,N,K : longword; const ALPHA:single; const A:TArray<nfloat>; const lda:longword; const B:TArray<nfloat>; const ldb:longword; const BETA:single; const C:TArray<nfloat>; const ldc:longword); overload;
begin
  TQNNSingleOPS.cblas_sgemm(CBLAS_Layout.CblasRowMajor, CBLAS_TRANSPOSE.CblasNoTrans, CBLAS_TRANSPOSE.CblasNoTrans, M, N, K, ALPHA, pnfloat(A), lda, pnfloat(B), ldb, BETA, pnfloat(C), ldc);
end;

procedure array_gemm_nt(const M,N,K : longword; const ALPHA:single; const A:TArray<nfloat>; const lda:longword; const B:TArray<nfloat>; const ldb:longword; const BETA:single; const C:TArray<nfloat>; const ldc:longword); overload;
begin
  TQNNSingleOPS.cblas_sgemm(CBLAS_Layout.CblasRowMajor, CBLAS_TRANSPOSE.CblasNoTrans, CBLAS_TRANSPOSE.CblasTrans, M, N, K, ALPHA, pnfloat(A), lda, pnfloat(B), ldb, BETA, pnfloat(C), ldc)
end;

procedure array_gemm_tn(const M,N,K : longword; const ALPHA:single; const A:TArray<nfloat>; const lda:longword; const B:TArray<nfloat>; const ldb:longword; const BETA:single; const C:TArray<nfloat>; const ldc:longword); overload;
begin
  TQNNSingleOPS.cblas_sgemm(CBLAS_Layout.CblasRowMajor, CBLAS_TRANSPOSE.CblasTrans, CBLAS_TRANSPOSE.CblasNoTrans, M, N, K, ALPHA, pnfloat(A), lda, pnfloat(B), ldb, BETA, pnfloat(C), ldc)
end;
{$T-}

var
  vk  : TQNNVulkan;

procedure testGemm();
const

  M = $1000;
  N = $1000;
  K = $1000;
  lda = K;
  ldb = N;
  ldc = N;
  //WORKGROUP_SIZE_X = 128;
  //WORKGROUP_SIZE_Y = 1;
  //WORKGROUP_SIZE_Z = 1;

  BN = 128;
  BM = 128;
var
  A, B, C, res : TArray<nfloat>;
  AA,BB, CC: TVulkanMemory;
  ss : uint64; f:single;
begin
  A := array_rand(M*lda, -10, 10);//[1,2,3,4,5,6,7,8,9];
  B := array_rand(K*ldb, -10, 10);
  C := array_rand(M*ldc, -10, 10);
  res := copy(C);
  AA := vk.createStorageMemory(length(A)*sizeof(nfloat));
  vk.pushToDevice(A, AA);
  BB := vk.createStorageMemory(length(B)*sizeof(nfloat));
  vk.pushToDevice(B, BB);
  CC := vk.createStorageMemory(M*ldc*sizeof(nfloat));
  vk.pushToDevice(C, CC);
  vk.preparePipeline(vkopGemm_nn_WarpTiling);
  ss := clock();
  array_gemm_nn(M, N, K, 1.5, A, lda, B, ldb, 0.5, res, ldc);
  //array_gemm_nt(M, N, K, 1.5, A, K, B, K, 0.5, res, N);
  f := (clock()-ss)/CLOCKS_PER_SEC;
  writeln('CPU : ', f:1:3,'s ', ((2*M*N*K div 1000000)/f)/1000000:1:3,' TFLOPs');


  ss := clock();
  vk.gemm(false, false, M, N, K, 1.5, AA, lda, BB, ldb, 0.5, CC, ldc);
  //vk.gemm(false, true, M, N, K, 1.5, AA, K, BB, K, 0.5, CC, N);
  vk.finish;
  f := (clock()-ss)/CLOCKS_PER_SEC;
  writeln('VULKAN : ', f:1:3,'s ', ((2*M*N*K div 1000000)/f)/1000000:1:3,' TFLOPs');

  vk.pullFromDevice(pointer(C), CC);
  setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(length(res), pointer(C), pointer(res)):0:3);
  array_stat(C);
  //writeln('');
  array_stat(res);
  vk.freeMemory(AA);
  vk.freeMemory(BB);
  vk.freeMemory(CC);
end;

procedure testElementWise();
const N = $80000;
  OPS = [vkopAdd, vkopMul];
var
  A, B, C, res : TArray<nfloat>;
  AA,BB, CC: TVulkanMemory;
  ss:Uint64; op: TQNNOperation;
begin

  AA := vk.createStorageMemory(N*SizeOf(single));
  BB := vk.createStorageMemory(N*SizeOf(single));
  CC := vk.createStorageMemory(N*SizeOf(single));

  for op in OPS do begin
    A := array_rand(N, -10, 10);
    B := array_rand(N, -10, 10);
    setLength(C, N);
    writeln(GetEnumName(TypeInfo(TQNNOperation), ord(op)), ' :');


    vk.pushToDevice(A, AA);
    vk.pushToDevice(B, BB);
    case op of
      vkopAdd: begin
        writeln('[ADD]');
        ss := clock();
        TQNNSingleOPS.QNNAdd(pointer(C), Pointer(A), pointer(B), N);
        writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
        ss := clock();
        vk.QNNAdd(CC, AA, BB, N);
        vk.finish();
        writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
        setLength(res, N);
        vk.pullFromDevice(res, CC);
        writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);
      end;

      //vkopSub: begin
      //writeln('[SUB]');
        //  ss := clock();
      //  TQNNSingleOPS.QNNSub(pointer(C), Pointer(A), pointer(B), N);
      //  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
      //  ss := clock();
      //  vk.QNNSub(CC, AA, BB, N);
      //  vk.finish();
      //  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
      //setLength(res, N);
      //vk.pullFromDevice(res, CC);
      //writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);
      //end;

      vkopMul: begin
        writeln('[MUL]');
        ss := clock();
        TQNNSingleOPS.QNNMul(pointer(C), Pointer(A), pointer(B), N);
        writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
        ss := clock();
        vk.QNNMul(CC, AA, BB, N);
        vk.finish();
        writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
        setLength(res, N);
        vk.pullFromDevice(res, CC);
        writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);
      end;
    end;
  end;


  //setLength(A, 0); setlength(B, 0);

  vk.freeMemory(AA);
  vk.freeMemory(BB);
  vk.freeMemory(CC);

end;

procedure testIM2Col();
const
  kH = 5; kW = 5; inCH = $40; inH = $200; inW = $200;
  STRIDE = 1; PADDING = kH div 2; DILATION = 1;
var
  A, B, C, res : TArray<nfloat>;
  AA,BB: TVulkanMemory;
  outH, outW : uint64;
  ss : clock_t;
begin
  A := array_rand(inH*inW*inCH, -100, 100);
  outH := (inH + 2 * PADDING - kH) div STRIDE + 1;
  outW := (inW + 2 * PADDING - kW) div STRIDE + 1;

  setLength(B, inCH*kH*kW*outH*outW);
  ss := clock();
  TQNNSingleOPS.QNNIm2Col(inCH, inH, inW, kH, kW, PADDING, PADDING, STRIDE, STRIDE, DILATION, DILATION, pointer(A), pointer(B), 0, 0, true);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');

  AA := vk.createStorageMemory(length(A)*sizeof(single));
  BB := vk.createStorageMemory(length(B)*sizeof(single));
  vk.pushToDevice(A, AA);
  ss := clock();
  vk.QNNIm2Col(inCH, inH, inW, kH, kW, PADDING, PADDING, STRIDE, STRIDE, DILATION, DILATION, AA, BB);
  vk.finish;
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, length(B));
  vk.pullFromDevice(Res, BB);
  vk.freeMemory(AA);
  vk.freeMemory(BB);

  writeln('MAX ABS DIFF : ', array_max_abs_diff(B, res):0:3);

  array_stat(B);
  array_stat(res);


end;

procedure testConv2D();
const
  kH = 5; kW = 5;
  inCH = 40; inH = $200; inW = $200;
  outCH = 80;
  STRIDE = 1; PADDING = KH div 2; BATCH = 1;
var
  src, weights, bias, dst, res : TArray<nfloat>;
  AA, WW, BB, DD : TVulkanMemory;
  outH, outW, outSpatial : longint;
  ss : clock_t;
begin
  outH := (inH + 2 * PADDING - kH) div STRIDE + 1;
  outW := (inW + 2 * PADDING - kW) div STRIDE + 1;
  outSpatial := outH * outW;

  src     := array_rand(inCH * inH * inW, -10, 10);
  weights := array_rand(outCH * inCH * kH * kW, -1, 1);
  bias    := array_rand(outCH, -10, 10);
  setLength(dst, outCH * outSpatial);
  setLength(res, outCH * outSpatial);

  ss := clock();
  TQNNSingleOPS.QNNConv2d(pointer(res), pointer(src), pointer(weights), pointer(bias),
    inCH, outCH, inH, inW, kH, kW, STRIDE, PADDING, BATCH);
  writeln('CPU : ', (clock() - ss) / CLOCKS_PER_SEC:1:3, 's');

  AA := vk.createStorageMemory(length(src) * sizeof(nfloat));
  vk.pushToDevice(src, AA);
  WW := vk.createStorageMemory(length(weights) * sizeof(nfloat));
  vk.pushToDevice(weights, WW);
  BB := vk.createStorageMemory(length(bias) * sizeof(nfloat));
  vk.pushToDevice(bias, BB);

  DD := vk.createStorageMemory(length(dst) * sizeof(nfloat));
  // original line was:
  // DD := vk.createStagingMemory(length(dst) * sizeof(nfloat));
  //vk.pushToDevice(dst, DD);   // BETA=0.0, so dst need not be initialized

  ss := clock();
  vk.QNNConv2d(DD, AA, WW, BB, inCH, outCH, inH, inW, kH, kW, STRIDE, PADDING, BATCH);
  vk.finish;
  writeln('VULKAN : ', (clock() - ss) / CLOCKS_PER_SEC:1:3, 's');

  vk.pullFromDevice(pointer(dst), DD);

  writeln('MAX ABS DIFF : ', array_max_abs_diff(dst, res):0:3);
  array_stat(dst);
  array_stat(res);

  vk.freeMemory(AA);
  vk.freeMemory(WW);
  vk.freeMemory(BB);
  vk.freeMemory(DD);
end;

procedure testNormalize();
const
  N = $800000;
  dim = $100;
var
  A, B, C, res : TArray<nfloat>;
  AA,BB, CC: TVulkanMemory;
  ss: UInt64;
begin
  A := array_rand(N, -10, 10);
  B := array_rand(dim, -10, 10);
  setLength(C, N);

  AA := vk.createStorageMemory(N*SizeOf(single));
  BB := vk.createStorageMemory(dim*SizeOf(single));
  CC := vk.createStorageMemory(N*SizeOf(single));

  ss := clock();
  TQNNSingleOPS.QNNNormRows(pointer(C), Pointer(A), pointer(B), N div dim, dim);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(C);
  vk.pushToDevice(A, AA);
  if assigned(B) then vk.pushToDevice(B, BB);
  ss := clock();
  vk.QNNNormRows(CC, AA, BB, N div dim, dim);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, CC);
  array_stat(res);
  //setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);

  vk.freeMemory(AA);
  vk.freeMemory(BB);
  vk.freeMemory(CC);

end;

procedure testRMSNormalize();
const
  N = $800000;
  dim = $100;
var
  A, B, C, res : TArray<nfloat>;
  AA,BB, CC: TVulkanMemory;
  ss: UInt64;
begin
  A := array_rand(N, -10, 10);
  B := array_rand(dim, -10, 10);
  setLength(C, N);

  AA := vk.createStorageMemory(N*SizeOf(single));
  BB := vk.createStorageMemory(dim*SizeOf(single));
  CC := vk.createStorageMemory(N*SizeOf(single));

  ss := clock();
  TQNNSingleOPS.QNNRMSNormRows(pointer(C), Pointer(A), pointer(B), N div dim, dim);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(C);
  vk.pushToDevice(A, AA);
  if assigned(B) then vk.pushToDevice(B, BB);
  ss := clock();
  vk.QNNRMSNormRows(CC, AA, BB, N div dim, dim);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, CC);
  array_stat(res);
  //setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);

  vk.freeMemory(AA);
  vk.freeMemory(BB);
  vk.freeMemory(CC);

end;

procedure testGroupNorm();
const
  batch    = 2;          // NEW : deliberately >1 - exercises b>0 workgroups (wg/num_groups decode + b*channels*spatial base offset)
  channels = $80;        // 128
  num_groups = $20;      // 32 -> channels_per_group = 4
  H = 512;               // kept as in the original test   (was: 64/32 in my shrunken variants)
  W = 512;               // kept as in the original test   (was: 64)
  N = batch*channels*H*W;   // NEW local const = $4000000 (67,108,864 elements) ; no unit-level N exists - the N=$1000 on line 1273 is local to testGemm
var
  src, gamma, dst, beta, res : TArray<nfloat>;      // was: src, gamma, dst, res ; beta is NEW : beta (QNNGroupNorm takes dst, src, gamma AND beta)
  srcVK, gammaVK, betaVK, dstVK: TVulkanMemory;          // was: srcVK,gammaVK,dstVK ; beta is NEW : device buffer for beta
  ss: UInt64;
begin
  src := array_rand(N, -10, 10);
  gamma := array_rand(channels, -10, 10);   // gamma (was: array_rand(dim, -10, 10))
  beta := array_rand(channels, -10, 10);   // NEW : beta ; was missing entirely - the old test only supplied one parameter tensor
  setLength(dst, N);

  srcVK := vk.createStorageMemory(N*SizeOf(single));
  gammaVK := vk.createStorageMemory(channels*SizeOf(single));   // gamma (was: dim*SizeOf(single))
  betaVK := vk.createStorageMemory(channels*SizeOf(single));   // NEW : beta device buffer ; was missing
  dstVK := vk.createStorageMemory(N*SizeOf(single));

  ss := clock();
  TQNNSingleOPS.QNNGroupNorm(pointer(dst), Pointer(src), pointer(gamma), pointer(beta), batch, channels, H, W, num_groups);   // was: (pointer(dst), Pointer(src), pointer(gamma), N div dim, dim) ; NEW pointer(beta) = beta
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(dst);
  vk.pushToDevice(src, srcVK);
  vk.pushToDevice(gamma, gammaVK);
  vk.pushToDevice(beta, betaVK);   // NEW : push beta to device ; was missing
  ss := clock();
  vk.QNNGroupNorm(dstVK, srcVK, gammaVK, betaVK, batch, channels, H, W, num_groups);   // was: (dstVK, srcVK, gammaVK, N div dim, dim) ; NEW beta = beta
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, dstVK);
  array_stat(res);
  //setLength(src, 0); setlength(gamma, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(dst)):0:3);

  vk.freeMemory(srcVK);
  vk.freeMemory(gammaVK);
  vk.freeMemory(betaVK);   // NEW : free beta device buffer ; was missing
  vk.freeMemory(dstVK);
end;

procedure testBatchNorm();
const
  batch    = 2;          // NEW : deliberately >1 - with batch=1, (i/spatial) never reaches 'channels', so the '% channels' wrap would go untested
  channels = $80;        // 128
  H = 512;               // kept as in the other tests
  W = 512;
  N = batch*channels*H*W;   // NEW local const = $4000000 (67,108,864 elements) ; no unit-level N exists - the N=$1000 on line 1273 is local to testGemm
var
  A, C, res : TArray<nfloat>;
  mean, variance, gamma, beta : TArray<nfloat>;
  AA, CC, Mmean, Mvar, Mgama, Mbeta: TVulkanMemory;
  ss: UInt64;
begin
  A := array_rand(N, -10, 10);
  setLength(C, N);
  mean     := array_rand(channels, -1, 1);      // NEW : running stats (small magnitude on purpose)
  variance := array_rand(channels, 0.5, 2);     // NEW : kept > 0 so sqrt() is well-defined
  gamma    := array_rand(channels, -1, 1);
  beta     := array_rand(channels, -1, 1);

  AA := vk.createStorageMemory(N*SizeOf(single));
  CC := vk.createStorageMemory(N*SizeOf(single));
  Mmean := vk.createStorageMemory(channels*SizeOf(single));
  Mvar  := vk.createStorageMemory(channels*SizeOf(single));
  Mgama := vk.createStorageMemory(channels*SizeOf(single));
  Mbeta := vk.createStorageMemory(channels*SizeOf(single));

  //--- pass 1 : no gamma/beta (the variant the VAE actually uses, quicknn_vae.pas:484/681) ---
  ss := clock();
  TQNNSingleOPS.QNNBatchNorm(pointer(C), Pointer(A), pointer(mean), pointer(variance), nil, nil, batch, channels, H, W);
  writeln('CPU (no gamma/beta) : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(C);
  vk.pushToDevice(A, AA);
  vk.pushToDevice(mean, Mmean);
  vk.pushToDevice(variance, Mvar);
  ss := clock();
  vk.QNNBatchNorm(CC, AA, Mmean, Mvar, batch, channels, H, W);   // NEW 4-param overload (hasGamma/hasBeta = 0 path)
  vk.finish();
  writeln('VULKAN (no gamma/beta) : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, CC);
  array_stat(res);

  writeln('[no gamma/beta] MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);

  //--- pass 2 : with gamma/beta (hasGamma/hasBeta = 1 path) ---
  ss := clock();
  TQNNSingleOPS.QNNBatchNorm(pointer(C), Pointer(A), pointer(mean), pointer(variance), pointer(gamma), pointer(beta), batch, channels, H, W);
  writeln('CPU (gamma/beta) : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(C);
  vk.pushToDevice(gamma, Mgama);
  vk.pushToDevice(beta, Mbeta);
  ss := clock();
  vk.QNNBatchNorm(CC, AA, Mmean, Mvar, Mgama, Mbeta, batch, channels, H, W);
  vk.finish();
  writeln('VULKAN (gamma/beta) : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, CC);
  array_stat(res);
  writeln('[gamma/beta] MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);

  vk.freeMemory(AA);
  vk.freeMemory(CC);
  vk.freeMemory(Mmean);
  vk.freeMemory(Mvar);
  vk.freeMemory(Mgama);
  vk.freeMemory(Mbeta);

end;

procedure testMeansVars();
const
  N = $800000;
  dim = $100;
var
  src, means, vars, means2, vars2 : TArray<nfloat>;
  srcVK, meansVK, varsVK: TVulkanMemory;
  ss: UInt64;
begin
  src := array_rand(N, -10, 10);
  setLength(means, N div dim);
  setLength(vars, N div dim);

  srcVK := vk.createStorageMemory(N*SizeOf(single));
  meansVK := vk.createStorageMemory((N div dim)*SizeOf(single));
  varsVK := vk.createStorageMemory((N div dim)*SizeOf(single));

  ss := clock();
  TQNNSingleOPS.QNNMeansVars(pointer(src), Pointer(means), pointer(vars), N div dim, dim);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(means);
  array_stat(vars);
  vk.pushToDevice(src, srcVK);

  ss := clock();
  vk.QNNMeansVars(srcVK, meansVK, varsVK, N div dim, dim);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(means2, N div dim);
  setLength(vars2, N div dim);
  vk.pullFromDevice(means2, meansVK);
  vk.pullFromDevice(vars2, varsVK);
  array_stat(means2);
  array_stat(vars2);

  writeln('[Means] MAX ABS DIFF : ', array_max_abs_diff(N div dim, pointer(means2), pointer(means)):0:3);
  writeln('[Vars ] MAX ABS DIFF : ', array_max_abs_diff(N div dim, pointer(vars2), pointer(vars)):0:3);

  vk.freeMemory(srcVK);
  vk.freeMemory(meansVK);
  vk.freeMemory(varsVK);

end;

procedure testFlashAttention();
const
  batch = 1;
  heads = 4;
var
  scale: Single;
  Qa, Ka, Va, C, res : TArray<nfloat>;
  MQ, MK, MV, CC: TVulkanMemory;
  nq, nk: longint;
  ss: UInt64;

  procedure runPass(const seq_q, seq_k, head_dim: longint);
  begin
    scale := 1.0/sqrt(head_dim);   // typical 1/sqrt(d) scaling
    nq := batch*heads*seq_q*head_dim;
    nk := batch*heads*seq_k*head_dim;

    Qa := array_rand(nq, -1, 1);
    Ka := array_rand(nk, -1, 1);
    Va := array_rand(nk, -1, 1);
    setLength(C, nq);

    MQ := vk.createStorageMemory(nq*SizeOf(single));
    MK := vk.createStorageMemory(nk*SizeOf(single));
    MV := vk.createStorageMemory(nk*SizeOf(single));
    CC := vk.createStorageMemory(nq*SizeOf(single));

    ss := clock();
    TQNNSingleOPS.QNNFlashAttention(pointer(C), pointer(Qa), pointer(Ka), pointer(Va), batch, heads, seq_q, seq_k, head_dim, scale);
    writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
    array_stat(C);
    vk.pushToDevice(Qa, MQ);
    vk.pushToDevice(Ka, MK);
    vk.pushToDevice(Va, MV);
    ss := clock();
    vk.QNNFlashAttention(CC, MQ, MK, MV, batch, heads, seq_q, seq_k, head_dim, scale);
    vk.finish();
    writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');

    setLength(res, nq);
    vk.pullFromDevice(res, CC);
    array_stat(res);
    writeln('MAX ABS DIFF [seq_q=', seq_q, ' seq_k=', seq_k, ' head_dim=', head_dim, '] : ', array_max_abs_diff(nq, pointer(res), pointer(C)):0:3);

    vk.freeMemory(MQ);
    vk.freeMemory(MK);
    vk.freeMemory(MV);
    vk.freeMemory(CC);
  end;
begin
  runPass(300, 352, 64);    // NEW : cross-attention shape ; 300%32<>0 and 352%64<>0 -> exercises both tail tiles
  runPass(256, 256, 128);   // NEW : head_dim=128 path (full O_DIMS dim-chunk)
end;

procedure testSoftmax();
const
  N = $8000;
  dim = $80;
var
  C, res : TArray<nfloat>;
  CC: TVulkanMemory;
  ss: UInt64;
begin
  C := array_rand(N, -10, 10);

  CC := vk.createStorageMemory(N*SizeOf(single));
  vk.pushToDevice(C, CC);

  ss := clock();
  TQNNSingleOPS.QNNSoftmaxRows(pointer(C), N div dim, dim);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(C);
  //array_print(C);
  ss := clock();
  vk.QNNSoftmaxRows(CC, N div dim, dim);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, CC);
  array_stat(res);
  //array_print(res);
  //setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(C)):0:3);

  vk.freeMemory(CC);

end;

procedure testGatedAdd();
const
  N = $800000;
  hidden = $4000;
var
  dst, gate, proj, res : TArray<nfloat>;
  dstVK, gateVK, projVK: TVulkanMemory;
  ss: UInt64;
begin
  proj := array_rand(N, -10, 10);
  gate := array_rand(hidden, -10, 10);
  setLength(dst, N);


  ss := clock();
  TQNNSingleOPS.QNNGatedAdd(pointer(dst), pointer(gate), pointer(proj), N div hidden, hidden);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(dst);
  //array_print(C);

  projVK := vk.createStorageMemory(N*SizeOf(single));
  vk.pushToDevice(pointer(proj), projVK);

  gateVK := vk.createStorageMemory(hidden*SizeOf(single));
  vk.pushToDevice(pointer(gate), gateVK);

  dstVK := vk.createStorageMemory(N*SizeOf(single));

  ss := clock();
  vk.QNNGatedAdd(dstVK, gateVK, projVK, N div hidden, hidden);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, dstVK);
  array_stat(res);
  //array_print(res);
  //setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(dst)):0:3);

  vk.freeMemory(projVK);
  vk.freeMemory(gateVK);
  vk.freeMemory(dstVK);

end;

procedure testSiluMul();
const
  N = $80000;
var
  dst, up, res : TArray<nfloat>;
  dstVK, upVK: TVulkanMemory;
  ss: UInt64;
begin
  dst := array_rand(N, -10, 10);
  up := array_rand(N, -10, 10);

  upVK := vk.createStorageMemory(N*SizeOf(single));
  vk.pushToDevice(up, upVK);

  dstVK := vk.createStorageMemory(N*SizeOf(single));
  vk.pushToDevice(dst, dstVK);

  ss := clock();
  TQNNSingleOPS.QNNSiluMul(pointer(dst), pointer(up), N);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(dst);
  //array_print(C);
  ss := clock();
  vk.QNNSiluMul(dstVK, upVK, N);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, N);
  vk.pullFromDevice(res, dstVK);
  array_stat(res);
  //array_print(res);
  //setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(N, pointer(res), pointer(dst)):0:3);

  vk.freeMemory(upVK);
  vk.freeMemory(dstVK);

end;

procedure testApplyRoPE();
const
  SEQ_LEN = $80;
  NUM_HEADS = $20;
  HEAD_DIM = $100;
  HALF_DIM = HEAD_DIM div 2;

var
  dst, cosIn, sinIn, res : TArray<nfloat>;
  dstVK, cosInVK, sinInVK: TVulkanMemory;
  ss: UInt64;
begin
  dst := array_rand(SEQ_LEN*NUM_HEADS*HEAD_DIM, -1, 1);
  cosIn := array_rand(SEQ_LEN*HALF_DIM, -10, 10);
  sinIn := array_rand(SEQ_LEN*HALF_DIM, -10, 10);

  dstVK := vk.createStorageMemory(length(dst)*SizeOf(single));
  vk.pushToDevice(dst, dstVK);


  ss := clock();
  TQNNSingleOPS.QNNApplyRoPE(pointer(dst), pointer(cosIn), pointer(sinIn), SEQ_LEN, NUM_HEADS, HEAD_DIM);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(dst);
  //array_print(C);

  cosInVK := vk.createStorageMemory(length(cosIn)*SizeOf(single));
  vk.pushToDevice(cosIn, cosInVK);
  sinInVK := vk.createStorageMemory(length(sinIn)*SizeOf(single));
  vk.pushToDevice(sinIn, sinInVK);
  ss := clock();
  vk.QNNApplyRoPE(dstVK, cosInVK, sinInVK, SEQ_LEN, NUM_HEADS, HEAD_DIM);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, length(dst));
  vk.pullFromDevice(res, dstVK);
  array_stat(res);
  //array_print(res);
  //setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(length(dst), pointer(res), pointer(dst)):0:3);

  vk.freeMemory(cosInVK);
  vk.freeMemory(sinInVK);
  vk.freeMemory(dstVK);

end;

procedure testApplyRoPE2D();
const
  SEQ_LEN = $80;
  NUM_HEADS = $20;
  HEAD_DIM = $100;
  HALF_DIM = HEAD_DIM div 2;

var
  dst, cosIn, sinIn, res : TArray<nfloat>;
  dstVK, cosInVK, sinInVK: TVulkanMemory;
  ss: UInt64;
begin
  dst := array_rand(SEQ_LEN*NUM_HEADS*HEAD_DIM, -1, 1);
  cosIn := array_rand(SEQ_LEN*HALF_DIM, -10, 10);
  sinIn := array_rand(SEQ_LEN*HALF_DIM, -10, 10);

  dstVK := vk.createStorageMemory(length(dst)*SizeOf(single));
  vk.pushToDevice(dst, dstVK);


  ss := clock();
  TQNNSingleOPS.QNNApplyRoPE2D(pointer(dst), pointer(cosIn), pointer(sinIn), SEQ_LEN, NUM_HEADS, HEAD_DIM);
  writeln('CPU : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  array_stat(dst);
  //array_print(C);

  cosInVK := vk.createStorageMemory(length(cosIn)*SizeOf(single));
  vk.pushToDevice(cosIn, cosInVK);
  sinInVK := vk.createStorageMemory(length(sinIn)*SizeOf(single));
  vk.pushToDevice(sinIn, sinInVK);
  ss := clock();
  vk.QNNApplyRoPE2D(dstVK, cosInVK, sinInVK, SEQ_LEN, NUM_HEADS, HEAD_DIM);
  vk.finish();
  writeln('VULKAN : ', (clock() - ss)/CLOCKS_PER_SEC:1:3,'s');
  setLength(res, length(dst));
  vk.pullFromDevice(res, dstVK);
  array_stat(res);
  //array_print(res);
  //setLength(A, 0); setlength(B, 0);
  writeln('MAX ABS DIFF : ', array_max_abs_diff(length(dst), pointer(res), pointer(dst)):0:3);

  vk.freeMemory(cosInVK);
  vk.freeMemory(sinInVK);
  vk.freeMemory(dstVK);

end;


{$endif}


initialization

{$ifdef TEST}
  //vk := TQNNVulkan.Create(0);
  //if IsConsole then
  //  writeln(vk.VulkanDevice.deviceProperties.properties.deviceName);
  ////vk.CheckExtention('');
  //
  //writeln(sLineBreak, 'GEMM');
  //testGemm();
  //
  ////writeln(sLineBreak, 'ADD');
  ////testElementWise();
  //
  //writeln(sLineBreak, 'IM2COL');
  //testIM2col();
  //
  //writeln(sLineBreak, 'Conv2D');
  //testConv2D();
  //
  //writeln(sLineBreak, 'Normalize');
  //testNormalize();
  //
  //writeln(sLineBreak, 'RMSNorm');
  //testRMSNormalize();
  //
  //writeln(sLineBreak, 'Group_morms');
  //testGroupNorm();

  //writeln(sLineBreak, 'batch_norm');
  //testBatchNorm();

  //writeln(sLineBreak, 'means_vars');
  //testMeansVars();
  //
  //writeln(sLineBreak, 'Softmax');
  //testSoftmax();
  //
  //writeln(sLineBreak, 'Flash Attention');
  //testFlashAttention();
  //
  //writeln(sLineBreak, 'Gated Add');
  //testGatedAdd();
  //
  //writeln(sLineBreak, 'SiluMul');
  //testSiluMul();

  //writeln(sLineBreak, 'ApplyRoPE');
  //testApplyRoPE();
  //
  //writeln(sLineBreak, 'ApplyRoPE2D');
  //testApplyRoPE();
  //readln;
{$endif}


(*
  A := array_rand(M*K, -5, 5);
  B := rand_array(N*K, -5, 5);
  AA := vk.createStorageMemory(M*K*sizeof(nfloat));
  BB := vk.createStorageMemory(N*K*sizeof(nfloat));
  setLength(C  , M*N);//C := array_rand(M*N, -10, 10);
  setLength(res, M*N);

  CC := vk.createStorageMemory(M*N*sizeof(nfloat));  //vk.pushToDevice(C, CC);

  //array_stat(A);
  //array_stat(B);
  //array_add(a, b, c);
  //array_stat(C);

  vk.preparePipeline(ord(opGemm_nn_WrapTiling), vk.loadShader('../src/vulkan/spv/' + copy(getEnumName(TypeInfo(TQNNOperation), ord(opGemm_nn_WrapTiling)), 3)+'.comp.float.spv'));
  //vk.preparePipeline(ord(opGemm_nt_WrapTiling), vk.loadShader('../src/vulkan/spv/' + copy(getEnumName(TypeInfo(TQNNOperation), ord(opGemm_nt_WrapTiling)), 3)+'.comp.float.spv'));
  //vk.preparePipeline(ord(opGemm_tn_WrapTiling), vk.loadShader('../src/vulkan/spv/' + copy(getEnumName(TypeInfo(TQNNOperation), ord(opGemm_tn_WrapTiling)), 3)+'.comp.float.spv'));
  //vk.preparePipeline(ord(opGemm_nn), vk.loadShader('../src/vulkan/spv/' + copy(getEnumName(TypeInfo(TQNNOperation), ord(opGemm_nn)), 3)+'.comp.float.spv'));

  writeln('work groups : ',  CEIL_DIV(N, BN), ' X ', CEIL_DIV(M, BM));


  vk.pushToDevice(A, AA);
  vk.pushToDevice(B, BB);
  vk.beginCommadBuffer;
  ms := GetTickCount64;

  //workgroups := (N+WORKGROUP_SIZE-1) div WORKGROUP_SIZE;

  //vk.dispatchPipeline(ord(opGemm_nn), [M, N, K, 1.0, AA, 0, K, BB, 0, N, 0.0, CC, 0, N],
  //                               (M + WORKGROUP_SIZE_X-1) div WORKGROUP_SIZE_X,
  //                               (N + WORKGROUP_SIZE_Y-1) div WORKGROUP_SIZE_Y,
  //                               1 //(K+WORKGROUP_SIZE_Z-1) div WORKGROUP_SIZE_Z
  //                    );


  vk.dispatchPipeline(ord(opGemm_nn_WrapTiling), [M, N, K, 1.0, AA.buffer, 0, K, BB.buffer, 0, N, 0.0, CC.buffer, 0, N],
                                 CEIL_DIV(N, BN), CEIL_DIV(M, BM)
                      );
  //vk.dispatchPipeline(ord(opGemm_nt_WrapTiling), [M, N, K, 1.0, AA.buffer, 0, K, BB.buffer, 0, K, 0.0, CC.buffer, 0, N],
  //                               CEIL_DIV(N, BN), CEIL_DIV(M, BM)
  //                    );

  vk.endCommandBuffer;
  vk.finish;
  vk.pullFromDevice(C, CC);
  writeln('GPU : ',GetTickCount64-ms,'ms');


  ms := GetTickCount64;
  //array_gemm_nt(M, N, K, 1.0, A, K, B, K, 0.0, res, N);
  array_gemm_nn(M, N, K, 1.0, A, K, B, N, 0.0, res, N);
  //array_gemm_tn(M, N, K, 1.0, A, M, B, N, 0.0, res, N);
  writeln('CPU : ',GetTickCount64-ms,'ms');
  writeln('CPU/GPU Diff: ', single(array_sum_sqr_diff(C, res)):1:6);

  writeln('Vulkan Compute:');
  array_print(C, 1);
  array_stat(C, 2);

  writeln('CPU Compute:');
  array_print(res, 1);
  array_stat(res, 2);


  //vk.dispatchPipeline(NN_SGEMM1_NN, args, workgroups);
  //vk.pullFromDevice(mems[2], storageMems[2]);

  vk.freeMemory(AA);
  vk.freeMemory(BB);
  vk.freeMemory(CC);
  vk.free;
  //array_add(length(res), pointer(mems[0]), pointer(mems[1]), pointer(res));
  //array_fma(3, 4, mems[0], mems[2]);

  //array_print_diff(C, res, 0.05);

  readln
*)

finalization
{$ifdef TEST}
  freeAndNil(vk)
{$endif}

end.

