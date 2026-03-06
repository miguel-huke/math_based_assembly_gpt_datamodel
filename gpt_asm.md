# GPT — Assembly Comentado
> Pseudoassembly descrevendo cada etapa do forward pass e treinamento de um GPT,  
> com a expressão matemática correspondente em cada bloco.

---

```asm
; ============================================================
;  GPT FORWARD PASS & TRAINING — x86-64 Pseudoassembly
;  Registradores simbólicos:
;    XMM* / YMM* → tensores float
;    RAX..RDX    → índices / contadores inteiros
;    [MEM:label] → endereço de memória do tensor
; ============================================================

section .data
    ; Hiperparâmetros globais
    N_LAYERS    dd  12          ; número de camadas transformer
    D_MODEL     dd  768         ; dimensão do modelo
    N_HEADS     dd  12          ; número de cabeças de atenção
    D_FF        dd  3072        ; dimensão feed-forward  (= 4 * D_MODEL)
    SEQ_LEN     dd  1024        ; comprimento máximo da sequência
    VOCAB_SIZE  dd  50257       ; tamanho do vocabulário
    DROPOUT_P   dd  0.1         ; probabilidade de dropout
    EPS         dd  1e-5        ; epsilon para layer norm

section .bss
    ; Buffers de trabalho
    tok_ids     resq SEQ_LEN            ; sequência de token IDs
    H_cur       resq SEQ_LEN*D_MODEL    ; hidden state atual
    Q_buf       resq N_HEADS*SEQ_LEN*64 ; buffer Q
    K_buf       resq N_HEADS*SEQ_LEN*64 ; buffer K
    V_buf       resq N_HEADS*SEQ_LEN*64 ; buffer V
    attn_scores resq N_HEADS*SEQ_LEN*SEQ_LEN
    logits_buf  resq SEQ_LEN*VOCAB_SIZE
    loss_val    resq 1

section .text
global _gpt_forward

; ============================================================
; 1. TOKENIZAÇÃO
;    x = [t_1, t_2, ..., t_n],  t_i ∈ ℤ,  t_i ∈ [0, |V|-1]
; ============================================================
tokenize:
    ; RDI = ponteiro para string de entrada
    ; RSI = ponteiro para tok_ids (saída)
    ; RCX = comprimento da sequência (saída em RAX)
    XOR     RAX, RAX            ; contador i = 0
.loop:
    CALL    bpe_encode          ; codifica próximo token → RBX
    MOV     [RSI + RAX*8], RBX  ; tok_ids[i] = token_id
    INC     RAX
    CMP     RAX, SEQ_LEN
    JL      .loop
    RET

; ============================================================
; 2. EMBEDDING DE TOKENS
;    E = W_e · one_hot(x),   W_e ∈ ℝ^{|V| × d}
; ============================================================
token_embed:
    ; RAX = token_id,  YMM0 = linha W_e[token_id]
    IMUL    RAX, RAX, D_MODEL   ; offset = token_id * d_model
    VMOVAPS YMM0, [W_e + RAX*8] ; carrega vetor de embedding
    VMOVAPS [H_cur], YMM0        ; H^(0)[0..d] = embedding
    RET

; ============================================================
; 3. POSITIONAL ENCODING
;    PE(pos,2i)   = sin(pos / 10000^{2i/d})
;    PE(pos,2i+1) = cos(pos / 10000^{2i/d})
; ============================================================
positional_encoding:
    XOR     RCX, RCX            ; pos = 0
.pos_loop:
    XOR     RDX, RDX            ; i = 0
.dim_loop:
    ; calcula expoente: 2i/d_model
    CVTSI2SD XMM1, RDX          ; xmm1 = (double)i
    MULSD    XMM1, [two]        ; xmm1 = 2i
    DIVSD    XMM1, [d_model_f]  ; xmm1 = 2i/d
    ; base 10000^(2i/d)
    MOVSD    XMM2, [ten_k]      ; xmm2 = 10000
    CALL     pow_sd             ; xmm0 = 10000^(2i/d)
    DIVSD    XMM3, XMM0         ; xmm3 = pos / 10000^(2i/d)
    ; sin → posição par
    MOVSD    XMM4, XMM3
    CALL     sin_sd             ; xmm0 = sin(...)
    MOVSD    [PE + RCX*D_MODEL*8 + RDX*2*8], XMM0
    ; cos → posição ímpar
    MOVSD    XMM4, XMM3
    CALL     cos_sd             ; xmm0 = cos(...)
    MOVSD    [PE + RCX*D_MODEL*8 + (RDX*2+1)*8], XMM0
    INC     RDX
    CMP     RDX, D_MODEL/2
    JL      .dim_loop
    INC     RCX
    CMP     RCX, SEQ_LEN
    JL      .pos_loop
    RET

; ============================================================
; 4. INPUT COM POSIÇÃO
;    H^(0) = E + PE
; ============================================================
add_positional:
    ; YMM0 = embedding,  YMM1 = PE vetor
    VADDPS  YMM0, YMM0, YMM1   ; H^(0) = E + PE
    VMOVAPS [H_cur], YMM0
    RET

; ============================================================
; 5. PROJEÇÃO Q, K, V
;    Q = H·W_Q,  K = H·W_K,  V = H·W_V
; ============================================================
project_qkv:
    ; YMM0 = H,  [W_Q],[W_K],[W_V] em memória
    CALL    matmul              ; Q = H * W_Q
    VMOVAPS [Q_buf], YMM0
    CALL    matmul              ; K = H * W_K
    VMOVAPS [K_buf], YMM0
    CALL    matmul              ; V = H * W_V
    VMOVAPS [V_buf], YMM0
    RET

; ============================================================
; 6. SCALED DOT-PRODUCT ATTENTION
;    Attention(Q,K,V) = softmax( QK^T / sqrt(d_k) ) · V
; ============================================================
scaled_dot_attention:
    ; YMM0=Q, YMM1=K, YMM2=V
    CALL    matmul_transpose    ; YMM3 = Q · K^T
    VMOVAPS YMM3, YMM0
    SQRTSS  XMM4, [d_k_f]      ; xmm4 = sqrt(d_k)
    VDIVPS  YMM3, YMM3, XMM4  ; scores = QK^T / sqrt(d_k)
    ; aplica máscara causal antes do softmax
    CALL    apply_mask          ; YMM3 += M  (M_ij = 0 ou -inf)
    CALL    softmax             ; YMM3 = softmax(scores)
    CALL    matmul              ; YMM0 = softmax_scores · V
    RET

; ============================================================
; 7. MASKED ATTENTION (causal)
;    M_ij = 0 se j≤i,  -∞ se j>i
; ============================================================
apply_mask:
    ; RCX = i,  RDX = j
    MOV     RAX, RCX
    CMP     RDX, RAX            ; j <= i ?
    JLE     .zero               ; sim → soma 0
    MOVSS   XMM5, [neg_inf]     ; não → soma -inf
    VADDSS  XMM0, XMM0, XMM5
    RET
.zero:
    RET                         ; mantém score intacto

; ============================================================
; 8. MULTI-HEAD SELF-ATTENTION
;    MHA(H) = Concat(head_1,...,head_h) · W_O
;    head_i = Attention(H·W_Qi, H·W_Ki, H·W_Vi)
; ============================================================
multi_head_attention:
    XOR     RCX, RCX            ; head = 0
.head_loop:
    ; carrega W_Qi, W_Ki, W_Vi para cabeça RCX
    CALL    project_qkv
    CALL    scaled_dot_attention ; YMM0 = head_i
    ; concatena resultado no buffer
    CALL    concat_head
    INC     RCX
    CMP     RCX, N_HEADS
    JL      .head_loop
    ; projeção final
    CALL    matmul              ; YMM0 = Concat(...) * W_O
    RET

; ============================================================
; 9. RESIDUAL CONNECTION
;    H' = H + SubLayer(H)
; ============================================================
residual_add:
    ; YMM0 = SubLayer(H),  YMM1 = H (salvo antes)
    VADDPS  YMM0, YMM0, YMM1   ; H' = H + SubLayer(H)
    RET

; ============================================================
; 10. LAYER NORMALIZATION
;     LayerNorm(x) = γ · (x − μ)/(σ + ε) + β
;     μ = (1/d)·Σx_i,   σ = sqrt((1/d)·Σ(x_i−μ)²)
; ============================================================
layer_norm:
    ; YMM0 = x,  [gamma],[beta] em memória
    CALL    reduce_mean         ; XMM1 = μ
    VSUBPS  YMM2, YMM0, XMM1  ; x - μ
    CALL    reduce_std          ; XMM3 = σ
    ADDSS   XMM3, [eps]         ; σ + ε
    VDIVPS  YMM2, YMM2, XMM3  ; (x-μ)/(σ+ε)
    VMULPS  YMM2, YMM2, [gamma]; γ · ...
    VADDPS  YMM0, YMM2, [beta] ; + β
    RET

; ============================================================
; 11. FEED-FORWARD NETWORK
;     FFN(x) = max(0, x·W1 + b1)·W2 + b2,   d_ff = 4d
; ============================================================
feed_forward:
    ; YMM0 = x
    CALL    matmul              ; YMM0 = x * W1
    VADDPS  YMM0, YMM0, [b1]  ; + b1
    VPXOR   YMM1, YMM1, YMM1  ; YMM1 = 0
    VMAXPS  YMM0, YMM0, YMM1  ; ReLU: max(0, ...)
    CALL    matmul              ; YMM0 = relu * W2
    VADDPS  YMM0, YMM0, [b2]  ; + b2
    RET

; ============================================================
; 12. DROPOUT
;     Dropout(x) = x · Bernoulli(1−p) / (1−p)
; ============================================================
dropout:
    ; YMM0 = x,  XMM1 = p
    CALL    bernoulli_mask      ; YMM2 = mask ∈ {0,1}
    VMULPS  YMM0, YMM0, YMM2  ; x · mask
    MOVSS   XMM3, [one]
    SUBSS   XMM3, XMM1          ; 1 - p
    VDIVPS  YMM0, YMM0, XMM3  ; / (1 - p)
    RET

; ============================================================
; 13. LOGITS PROJECTION (UNEMBEDDING)
;     L = H^(N) · W_e^T,   L ∈ ℝ^{n × |V|}
; ============================================================
logits_proj:
    ; YMM0 = H^(N)
    CALL    matmul_transpose_We ; YMM0 = H * W_e^T
    VMOVAPS [logits_buf], YMM0
    RET

; ============================================================
; 14. SOFTMAX
;     P(t_i=k) = exp(L_k) / Σ_j exp(L_j)
; ============================================================
softmax:
    ; YMM0 = vetor de logits L
    CALL    vexp                ; YMM0 = exp(L)
    CALL    reduce_sum          ; XMM1 = Σ exp(L_j)
    VDIVPS  YMM0, YMM0, XMM1  ; P = exp(L) / Σ
    RET

; ============================================================
; 15. CROSS-ENTROPY LOSS
;     𝓛 = −(1/n) · Σ_i log P(t_i = y_i)
; ============================================================
cross_entropy:
    ; YMM0 = P (probabilidades),  [labels] = y_i
    XOR     RCX, RCX            ; i = 0
    XORPS   XMM2, XMM2          ; acumulador = 0
.loss_loop:
    MOV     RAX, [labels + RCX*8]
    MOVSS   XMM3, [YMM0 + RAX*4] ; P(t_i = y_i)
    CALL    log_ss              ; log(P(...))
    ADDSS   XMM2, XMM3
    INC     RCX
    CMP     RCX, SEQ_LEN
    JL      .loss_loop
    DIVSS   XMM2, [n_f]         ; / n
    XORPS   XMM3, XMM3
    SUBSS   XMM3, XMM2          ; negativo
    MOVSS   [loss_val], XMM3
    RET

; ============================================================
; 16. BACKPROPAGATION
;     ∂𝓛/∂W = (∂𝓛/∂H) · (∂H/∂W)
; ============================================================
backprop:
    ; RDI = camada atual (de N-1 a 0)
    CALL    grad_output         ; ∂𝓛/∂H^(N)
.layer_loop:
    CALL    grad_ffn            ; gradiente da FFN
    CALL    grad_attn           ; gradiente da atenção
    CALL    grad_norm           ; gradiente da LayerNorm
    DEC     RDI
    JNZ     .layer_loop
    CALL    grad_embed          ; gradiente do embedding
    RET

; ============================================================
; 17. GRADIENT CLIPPING
;     g ← g · τ / max(τ, ‖g‖)
; ============================================================
grad_clip:
    ; YMM0 = gradientes,  XMM1 = τ (threshold)
    CALL    l2_norm             ; XMM2 = ‖g‖
    MAXSS   XMM2, XMM1          ; max(τ, ‖g‖)
    VDIVPS  YMM3, YMM0, XMM2  ; g / max(τ,‖g‖)
    VMULPS  YMM0, YMM3, XMM1  ; · τ
    RET

; ============================================================
; 18. WEIGHT UPDATE (SGD base)
;     W ← W − η · ∇_W 𝓛
; ============================================================
weight_update:
    ; YMM0 = ∇_W 𝓛,  XMM1 = η (learning rate)
    VMULPS  YMM0, YMM0, XMM1  ; η · ∇W
    VSUBPS  [W_cur], [W_cur], YMM0 ; W ← W − η·∇W
    RET

; ============================================================
; 19. TEMPERATURE SAMPLING
;     P_τ(k) = exp(L_k/τ) / Σ_j exp(L_j/τ)
; ============================================================
temperature_sample:
    ; YMM0 = logits L,  XMM1 = τ
    VDIVPS  YMM0, YMM0, XMM1  ; L / τ
    CALL    softmax             ; softmax(L/τ)
    RET

; ============================================================
; 20. TOP-K SAMPLING
;     P'(k) = P(k)·𝟏[k ∈ top-k] / Σ_{j∈top-k} P(j)
; ============================================================
topk_sample:
    ; YMM0 = P,  RCX = k
    CALL    partial_sort        ; ordena e zera P fora top-k
    CALL    reduce_sum          ; XMM1 = Σ_{j∈top-k} P(j)
    VDIVPS  YMM0, YMM0, XMM1  ; normaliza
    RET

; ============================================================
; 21. TOP-P (NUCLEUS) SAMPLING
;     S = min{S': Σ_{k∈S'} P(k) ≥ p}
; ============================================================
topp_sample:
    ; YMM0 = P (ordenado desc.),  XMM1 = p
    CALL    cumsum              ; YMM2 = soma acumulada
    CALL    threshold_mask      ; zera após cumsum ≥ p
    CALL    reduce_sum          ; renormaliza
    VDIVPS  YMM0, YMM0, XMM1
    RET

; ============================================================
; 22. KV CACHE (ATUALIZAÇÃO INCREMENTAL)
;     K^(t) = [K^(t-1) ; k_t],   V^(t) = [V^(t-1) ; v_t]
; ============================================================
kv_cache_update:
    ; RSI = ponteiro para K_cache,  YMM0 = k_t novo
    MOV     RDI, [cache_size]   ; offset atual
    VMOVAPS [RSI + RDI*8], YMM0 ; append k_t
    INC     QWORD [cache_size]
    ; idem para V
    VMOVAPS [V_cache + RDI*8], YMM1
    RET

; ============================================================
; 23. RLHF — REWARD MODEL
;     r_θ(x,y) = W^T · h(x,y)
; ============================================================
reward_model:
    ; YMM0 = h(x,y) (hidden state do par prompt+resposta)
    CALL    matmul_transpose    ; XMM0 = W^T · h
    MOVSS   [reward_val], XMM0
    RET

; ============================================================
; 24. RLHF — PPO OBJECTIVE
;     𝓛^PPO = 𝔼[min(r_t(θ)·Â_t, clip(r_t(θ),1-ε,1+ε)·Â_t)]
; ============================================================
ppo_objective:
    ; XMM0 = r_t(θ),  XMM1 = Â_t (advantage),  XMM2 = ε
    MULSS   XMM3, XMM0, XMM1   ; r_t · Â_t
    ; clip(r_t, 1-ε, 1+ε)
    MOVSS   XMM4, [one]
    SUBSS   XMM4, XMM2          ; 1 - ε
    MAXSS   XMM5, XMM0, XMM4   ; max(r_t, 1-ε)
    MOVSS   XMM6, [one]
    ADDSS   XMM6, XMM2          ; 1 + ε
    MINSS   XMM5, XMM5, XMM6   ; min(..., 1+ε)
    MULSS   XMM5, XMM5, XMM1   ; clipped · Â_t
    MINSS   XMM0, XMM3, XMM5   ; min(unclipped, clipped)
    ; acumula esperança
    CALL    reduce_mean
    RET
```
