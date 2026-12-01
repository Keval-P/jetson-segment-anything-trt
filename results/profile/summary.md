
### sam2.1-small: encoder engine, FP16, 91.6 ms per image (sum of 225 layers)

| Kind of layer | ms | Share |
|---|---|---|
| linear / matrix multiply | 29.37 | 32 % |
| layout: transpose / reshape / slice / window partition | 25.94 | 28 % |
| attention (fused MHA) | 16.01 | 17 % |
| layer norm | 7.30 | 8 % |
| other | 6.66 | 7 % |
| convolution / pooling | 4.21 | 5 % |
| resize (position-embedding interpolation) | 1.78 | 2 % |
| pointwise (GELU, add, ...) | 0.33 | 0 % |

### efficientsam-s: encoder engine, FP16, 59.3 ms per image (sum of 92 layers)

| Kind of layer | ms | Share |
|---|---|---|
| attention (fused MHA) | 34.48 | 58 % |
| linear / matrix multiply | 13.40 | 23 % |
| other | 6.00 | 10 % |
| layer norm | 3.42 | 6 % |
| convolution / pooling | 1.56 | 3 % |
| layout: transpose / reshape / slice / window partition | 0.43 | 1 % |
