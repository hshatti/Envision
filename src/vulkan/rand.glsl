//  Pseudorandom number generators
// https://en.wikipedia.org/wiki/Mersenne_Twister

//#extension GL_ARB_gpu_shader_int64 : require

#define NR 624
#define MR 397
#define wR 32
#define RR 31
#define UMASK (0xffffffffU << RR)
#define LMASK (0xffffffffU >> (wR-RR))
#define AR 0x9908b0dfU
#define UR 11
#define SR 7
#define TR 15
#define LR 18
#define BR 0x9d2c5680U
#define CR 0xefc60000U
#define FR 1812433253U
#define RANDOM_MAX 0x10000000UL

struct
{
    uint state_array[NR];         // the array for the state vector
    int state_index;               // index into state vector array, 0 <= state_index <= NR-1   always
} state;  

void init_mt(uint seed)
{
    uint[] state_array = state.state_array;

    state_array[0] = seed;                          // suggested initial seed = 19650218UL

    for (uint i=1; i<NR; i++)
    {
        seed = FR * (seed ^ (seed >> (wR-2))) + i;    // Knuth TAOCP Vol2. 3rd Ed. P.106 for multiplier.
        state_array[i] = seed;
    }

    state.state_index = 0;
}


/*func */
uint rand_mt()
{
    uint state_array[] = state.state_array;

    int k = state.state_index;      // point to current state location
                                     // 0 <= state_index <= NR-1   always

//  int k = k - NR;                   // point to state NR iterations before
//  if (k < 0) k += NR;               // modulo NR circular indexing
                                     // the previous 2 lines actually do nothing
                                     //  for illustration only

    int j = k - (NR-1);               // point to state NR-1 iterations before
    if (j < 0) j += NR;               // modulo NR circular indexing

    uint x = (state_array[k] & UMASK) | (state_array[j] & LMASK);

    uint xA = x >> 1;
    if (bool(x & 1)) xA ^= AR;

    j = k - (NR-MR);                   // point to state NR-MR iterations before
    if (j < 0) j += NR;               // modulo NR circular indexing

    x = state_array[j] ^ xA;         // compute next value in the state
    state_array[k++] = x;            // update new state value

    if (k >= NR) k = 0;               // modulo NR circular indexing
    state.state_index = k;

    uint y = x ^ (x >> UR);       // tempering
             y = y ^ ((y << SR) & BR);
             y = y ^ ((y << TR) & CR);
    uint z = y ^ (y >> LR);

    return z;
}


// https://en.wikipedia.org/wiki/Xorshift
/*func */
uint64_t rand_xorshift(const uint64_t seed){
  //ulong res = ((seed + get_global_linear_id()) * 0x5DEECE66DL + 0xBL) & ((1L << 48) - 1);
  //return (res >> 16) % RANDOM_MAX;
  //      uint x = seed + get_global_linear_id();
    uint64_t x = seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x *= 0x2545F4914F6CDD1DUL;
    //seed = x;
    return x%RANDOM_MAX;
}

   