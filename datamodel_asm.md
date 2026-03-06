# Modelo de Dados — Assembly Comentado
> Pseudoassembly descrevendo cada estrutura de dados do GPT,  
> com a expressão matemática correspondente em cada bloco.

---

```asm
; ============================================================
;  GPT DATA MODEL — x86-64 Pseudoassembly
;  Cada seção representa uma estrutura de dados do modelo,
;  com layout de memória, tipos e invariantes matemáticos.
; ============================================================

; ============================================================
; 1. TOKEN
;    t_i ∈ ℤ,   t_i ∈ [0, |V|−1]
; ============================================================
section .data
    ; um token é um inteiro de 64 bits sem sinal
    ; invariante: 0 ≤ token_id < VOCAB_SIZE
struc Token
    .id     resq 1      ; uint64  — índice no vocabulário
endstruc
    ; validação:
    ;   CMP   RAX, VOCAB_SIZE
    ;   JAE   .out_of_range    ; rejeita se ≥ |V|

; ============================================================
; 2. VOCABULARY
;    V = {(i, s_i)}_{i=0}^{|V|−1},   s_i ∈ Σ*
; ============================================================
struc VocabEntry
    .token_id   resq 1      ; uint64   — índice i
    .str_ptr    resq 1      ; uint64*  — ponteiro para string s_i
    .str_len    resd 1      ; uint32   — comprimento |s_i|
    .pad        resd 1      ; padding alinhamento
endstruc
    ; tabela completa: array de |V| entradas
    ; base: [vocab_table],  stride: VocabEntry_size
    ; lookup:
    ;   IMUL  RAX, token_id, VocabEntry_size
    ;   MOV   RBX, [vocab_table + RAX + VocabEntry.str_ptr]

; ============================================================
; 3. EMBEDDING MATRIX
;    W_e ∈ ℝ^{|V| × d}
; ============================================================
struc EmbeddingMatrix
    .data       resq 1      ; float32* — ponteiro para dados
    .vocab_size resd 1      ; uint32   = |V|
    .d_model    resd 1      ; uint32   = d
    ; total bytes = |V| × d × 4
endstruc
    ; acesso à linha t_i:
    ;   IMUL  RAX, token_id, D_MODEL
    ;   VMOVAPS YMM0, [W_e.data + RAX*4]   ; vetor de dim d
    ; invariante: W_e.data alinhado em 32 bytes (AVX)

; ============================================================
; 4. INPUT SEQUENCE
;    X ∈ ℤ^{B × n},   B = batch,  n = seq_len
; ============================================================
struc InputSequence
    .data       resq 1      ; uint64*  — token IDs
    .batch_size resd 1      ; uint32   = B
    .seq_len    resd 1      ; uint32   = n
    ; stride entre amostras: n × 8 bytes
endstruc
    ; acesso a X[b, i]:
    ;   IMUL  RAX, batch_idx, SEQ_LEN
    ;   ADD   RAX, seq_idx
    ;   MOV   RBX, [X.data + RAX*8]

; ============================================================
; 5. HIDDEN STATE
;    H ∈ ℝ^{B × n × d}
; ============================================================
struc HiddenState
    .data       resq 1      ; float32*
    .batch_size resd 1      ; B
    .seq_len    resd 1      ; n
    .d_model    resd 1      ; d
    .pad        resd 1
    ; stride[0] = n × d × 4  (entre batches)
    ; stride[1] = d × 4       (entre posições)
endstruc
    ; acesso a H[b, i, j]:
    ;   RAX = b*(n*d) + i*d + j
    ;   MOVSS XMM0, [H.data + RAX*4]
    ; invariante: dtype float32, layout row-major C

; ============================================================
; 6. Q, K, V TENSORS
;    Q, K ∈ ℝ^{B × h × n × d_k}
;    V    ∈ ℝ^{B × h × n × d_v}
;    d_k = d_v = d / h
; ============================================================
struc QKVTensor
    .data       resq 1      ; float32*
    .batch_size resd 1      ; B
    .n_heads    resd 1      ; h
    .seq_len    resd 1      ; n
    .head_dim   resd 1      ; d_k  (= d/h)
    ; stride[0] = h×n×d_k×4
    ; stride[1] = n×d_k×4
    ; stride[2] = d_k×4
endstruc
    ; validação:
    ;   MOV  EAX, [D_MODEL]
    ;   CDQ
    ;   IDIV DWORD [N_HEADS]   ; d_k = d / h
    ;   MOV  [QKV.head_dim], EAX

; ============================================================
; 7. ATTENTION MASK
;    M ∈ {0, −∞}^{n × n}
; ============================================================
struc AttentionMask
    .data       resq 1      ; float32*  (0.0f ou -inf)
    .seq_len    resd 1      ; n
    ; layout: n × n float32, row-major
    ; M[i,j] = 0.0  se j ≤ i   (posição visível)
    ;         = -inf se j > i   (posição mascarada)
endstruc
    ; construção da máscara triangular inferior:
    ; RAX = i,  RBX = j
    ;   CMP   RBX, RAX
    ;   JLE   .visible
    ;   MOVSS [mask + (RAX*n+RBX)*4], [neg_inf]
    ;   JMP   .next
    ; .visible:
    ;   MOVSS [mask + (RAX*n+RBX)*4], [zero_f]

; ============================================================
; 8. ATTENTION SCORES
;    A = (Q·K^T)/sqrt(d_k) + M ∈ ℝ^{B × h × n × n}
; ============================================================
struc AttentionScores
    .data       resq 1      ; float32*
    .batch_size resd 1      ; B
    .n_heads    resd 1      ; h
    .seq_len_q  resd 1      ; n  (linhas)
    .seq_len_k  resd 1      ; n  (colunas)
    ; derivado: A = QK^T/sqrt(d_k) + M
    ; antes do softmax → valores em ℝ ∪ {−∞}
endstruc

; ============================================================
; 9. ATTENTION WEIGHTS
;    Â = softmax(A) ∈ [0,1]^{B × h × n × n}
;    invariante: Σ_j Â_{ij} = 1  ∀ i
; ============================================================
struc AttentionWeights
    .data       resq 1      ; float32*
    .batch_size resd 1      ; B
    .n_heads    resd 1      ; h
    .seq_len    resd 1      ; n
    .pad        resd 1
    ; invariante pós-softmax:
    ;   todo elemento ∈ [0, 1]
    ;   soma de cada linha = 1.0
endstruc
    ; verificação de invariante (debug):
    ;   CALL  reduce_sum_row   ; XMM0 = Σ_j Â_{i,*}
    ;   COMISS XMM0, [one_f]
    ;   JNE   .norm_error

; ============================================================
; 10. FFN WEIGHTS
;     W1 ∈ ℝ^{d × d_ff},  W2 ∈ ℝ^{d_ff × d},  d_ff = 4d
; ============================================================
struc FFNWeights
    .W1_data    resq 1      ; float32*  — matriz W1
    .b1_data    resq 1      ; float32*  — bias b1
    .W2_data    resq 1      ; float32*  — matriz W2
    .b2_data    resq 1      ; float32*  — bias b2
    .d_model    resd 1      ; d
    .d_ff       resd 1      ; d_ff = 4 × d
    ; W1: d_model × d_ff × 4 bytes
    ; W2: d_ff × d_model × 4 bytes
endstruc
    ; validação:
    ;   MOV  EAX, [FFN.d_model]
    ;   SHL  EAX, 2            ; × 4
    ;   CMP  EAX, [FFN.d_ff]
    ;   JNE  .ffn_dim_error

; ============================================================
; 11. LAYER NORM PARAMETERS
;     γ, β ∈ ℝ^d
; ============================================================
struc LayerNormParams
    .gamma      resq 1      ; float32*  — escala  (γ)
    .beta       resq 1      ; float32*  — deslocamento (β)
    .d_model    resd 1      ; d
    .pad        resd 1
    ; inicialização padrão: γ = 1, β = 0
endstruc
    ; init:
    ;   CALL  fill_ones   [LN.gamma], D_MODEL
    ;   CALL  fill_zeros  [LN.beta],  D_MODEL

; ============================================================
; 12. KV CACHE
;     𝒞 = {(K^(l), V^(l))}_{l=1}^{N}
;     K^(l), V^(l) ∈ ℝ^{B × h × t × d_k}   (t cresce a cada token)
; ============================================================
struc KVCacheLayer
    .K_data     resq 1      ; float32*  — cache de Keys
    .V_data     resq 1      ; float32*  — cache de Values
    .batch_size resd 1      ; B
    .n_heads    resd 1      ; h
    .max_len    resd 1      ; capacidade máxima (= SEQ_LEN)
    .cur_len    resd 1      ; t  (tokens já gerados)
    .head_dim   resd 1      ; d_k
    .pad        resd 1
endstruc
    ; append k_t na camada l:
    ;   MOV   RAX, [KVC.cur_len]
    ;   IMUL  RBX, RAX, HEAD_DIM*4
    ;   VMOVAPS [KVC.K_data + RBX], YMM0   ; K^(l)[:,:,t,:] = k_t
    ;   INC   DWORD [KVC.cur_len]

; ============================================================
; 13. LOGITS
;     L ∈ ℝ^{B × n × |V|}
; ============================================================
struc Logits
    .data       resq 1      ; float32*
    .batch_size resd 1      ; B
    .seq_len    resd 1      ; n
    .vocab_size resd 1      ; |V|
    .pad        resd 1
    ; derivado: L = H^(N) · W_e^T
    ; valores em ℝ (não normalizados)
endstruc

; ============================================================
; 14. PROBABILITIES
;     P ∈ [0,1]^{B × n × |V|}
;     invariante: Σ_k P_{i,k} = 1  ∀ i
; ============================================================
struc Probabilities
    .data       resq 1      ; float32*
    .batch_size resd 1      ; B
    .seq_len    resd 1      ; n
    .vocab_size resd 1      ; |V|
    .pad        resd 1
    ; derivado: P = softmax(L)
    ; cada slice P[b,i,:] é uma distribuição de prob.
endstruc

; ============================================================
; 15. LOSS
;     𝓛 ∈ ℝ_{≥0}   (escalar)
; ============================================================
struc LossValue
    .value      resd 1      ; float32  — 𝓛 = −(1/n)Σ log P(y_i)
    .pad        resd 3
    ; invariante: .value ≥ 0
    ; lower bound teórico: 0  (predição perfeita)
endstruc

; ============================================================
; 16. GRADIENTS
;     ∇_W 𝓛 ∈ ℝ^{dim(W)},   ∀W ∈ Θ
; ============================================================
struc GradBuffer
    .data       resq 1      ; float32*  — mesmo shape que W
    .num_params resd 1      ; |W|  (número de elementos)
    .pad        resd 1
    ; após backward:
    ;   ∇_W 𝓛[i] = ∂𝓛/∂W_i
    ; zeragem antes de cada batch:
    ;   CALL fill_zeros  [GradBuffer.data], num_params
endstruc

; ============================================================
; 17. HYPERPARAMETERS
;     ℋ = {N, d, h, d_ff, n_max, |V|, p} ∈ ℤ^6 × [0,1]
; ============================================================
struc Hyperparams
    .n_layers   resd 1      ; N      — número de camadas
    .d_model    resd 1      ; d      — dimensão do modelo
    .n_heads    resd 1      ; h      — cabeças de atenção
    .d_ff       resd 1      ; d_ff   — dim feed-forward (=4d)
    .seq_len    resd 1      ; n_max  — comprimento máximo
    .vocab_size resd 1      ; |V|    — tamanho do vocabulário
    .dropout_p  resd 1      ; p      — taxa de dropout ∈ [0,1]
    .pad        resd 1
endstruc
    ; validações:
    ;   MOV  EAX, [HP.d_model]
    ;   CDQ
    ;   IDIV DWORD [HP.n_heads]
    ;   TEST EDX, EDX
    ;   JNZ  .head_div_error   ; d deve ser divisível por h
    ;
    ;   MOVSS XMM0, [HP.dropout_p]
    ;   COMISS XMM0, [zero_f]
    ;   JB    .dropout_range_error
    ;   COMISS XMM0, [one_f]
    ;   JA    .dropout_range_error
```
