#include "models.h"

// the cache slots after the physical layers repeat the core [core_start, core_end) for each later pass
void llama_model_llama_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_llama::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,   core_start);
    ml.get_key(LLM_KV_LOOP_END,     core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,   n_passes);
    ml.get_key(LLM_KV_LOOP_VARYING, varying, false);

    n_phys = hparams.n_layer();

    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys) {
        throw std::runtime_error(format("llama_loop: invalid loop core [%u, %u) with %u passes for %d layers",
                core_start, core_end, n_passes, n_phys));
    }

    merge        = params.loop_kv_merge;
    merge_decay  = params.loop_kv_decay;
    merge_renorm = params.loop_kv_renorm;
    hparams.loop_kv_merge = (uint8_t) merge;

    if (merge != LLAMA_LOOP_KV_MERGE_NONE) {
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            throw std::runtime_error("llama_loop: the KV merge requires dense attention (no sliding window)");
        }
        if (merge == LLAMA_LOOP_KV_MERGE_EMA && (merge_decay < 0.0f || merge_decay > 1.0f)) {
            throw std::runtime_error("llama_loop: the KV merge decay must be in [0, 1]");
        }
        // the revisits share the cache cells of the first pass, the cache keeps n_phys slots
        LLAMA_LOG_INFO("%s: llama_loop: layers [%u, %u) x %u passes, KV merge %s%s\n",
                __func__, core_start, core_end, n_passes,
                merge == LLAMA_LOOP_KV_MERGE_MEAN ? "mean" : "ema",
                merge_renorm ? " + renorm" : "");
        return;
    }

    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("llama_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    LLAMA_LOG_INFO("%s: llama_loop: layers [%u, %u) x %u passes, %zu cache slots\n",
            __func__, core_start, core_end, n_passes, n_slot);

    // expand to the cache slots and register layer_reuse so load_tensors() aliases weights and device splits
    hparams.n_layer_all = n_slot;
    layer_reuse.reserve(n_slot - n_phys);
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const uint32_t p = core_start + (il - n_phys) % (core_end - core_start);
        layer_reuse.push_back(p);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.rope_pattern[il]      = hparams.rope_pattern[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

llama_rope_params llama_model_llama_loop::get_rope_params(const llama_cparams & cparams, int il) const {
    if (il >= n_phys) {
        il = layer_reuse[il - n_phys];
    }
    return llama_model::get_rope_params(cparams, il);
}

std::unique_ptr<llm_graph_context> llama_model_llama_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_llama_loop::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_llama_loop &>(model);

    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    if (m.merge != LLAMA_LOOP_KV_MERGE_NONE && !cparams.flash_attn) {
        throw std::runtime_error("llama_loop: the KV merge requires flash attention (the V cache must not be transposed)");
    }

    // the visits: prelude, n_passes passes over the core, coda
    struct visit {
        int il;   // cache slot
        int ip;   // physical layer (weights)
        int pass; // 0-based pass over the core
    };
    std::vector<visit> visits;
    for (int il = 0; il < (int) m.core_start; ++il) {
        visits.push_back({il, il, 0});
    }
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        for (uint32_t ip = m.core_start; ip < m.core_end; ++ip) {
            const int il = m.merge != LLAMA_LOOP_KV_MERGE_NONE ? (int) ip :
                pass == 0 ? (int) ip :
                (int) (m.n_phys + (pass - 1)*(m.core_end - m.core_start) + (ip - m.core_start));
            visits.push_back({il, (int) ip, (int) pass});
        }
    }
    for (int il = (int) m.core_end; il < m.n_phys; ++il) {
        visits.push_back({il, il, 0});
    }

    // blend the K/V of a revisit into the cache cells that the earlier passes wrote in this graph:
    // merged = w_old*old + (1 - w_old)*new, optionally rescaled to the norm of the new rows.
    // the gather of the old values is expanded before the set_rows of build_attn, so it reads
    // the previous-pass state (restoring primal scale and Hadamard basis before blending);
    // the cache keeps one slot per physical layer
    auto merge_kv = [&](ggml_tensor * cur, ggml_tensor * idxs, ggml_tensor * storage,
            ggml_tensor * rot, ggml_tensor * scale, float w_old) {
        const int64_t n_embd_gqa = cur->ne[0]*cur->ne[1];

        ggml_tensor * s2 = storage->ne[2] > 1 ?
            ggml_reshape_2d(ctx0, storage, n_embd_gqa, storage->ne[1]*storage->ne[2]) :
            ggml_reshape_2d(ctx0, storage, n_embd_gqa, storage->ne[1]);

        ggml_tensor * old = ggml_get_rows(ctx0, s2, idxs); // [n_embd_gqa, n_tokens]
        if (scale) {
            old = ggml_mul(ctx0, old, scale);
        }
        if (rot) {
            old = llama_mul_mat_hadamard(ctx0, old, rot);
            old = ggml_reshape_2d(ctx0, old, n_embd_gqa, cur->ne[2]);
        }

        ggml_tensor * nw = ggml_view_2d(ctx0, cur, n_embd_gqa, cur->ne[2], cur->nb[2], 0);
        if (nw->type != GGML_TYPE_F32) {
            nw = ggml_cast(ctx0, nw, GGML_TYPE_F32);
        }

        ggml_tensor * merged = ggml_add(ctx0,
                ggml_scale(ctx0, old,      w_old),
                ggml_scale(ctx0, nw, 1.0f - w_old));

        if (m.merge_renorm) {
            ggml_tensor * s = ggml_div(ctx0,
                    ggml_l2_norm(ctx0, nw,     1e-6f),
                    ggml_l2_norm(ctx0, merged, 1e-6f));
            merged = ggml_mul(ctx0, merged, s);
        }

        return ggml_reshape_3d(ctx0, merged, cur->ne[0], cur->ne[1], cur->ne[2]);
    };

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_kv * inp_attn = build_attn_inp_kv();

    // the merge gathers cache rows with ggml_get_rows, which requires I32 indices
    if (m.merge != LLAMA_LOOP_KV_MERGE_NONE) {
        inp_attn->self_k_idxs32 = inp_attn->mctx->build_input_k_idxs32(ctx0, ubatch);
        inp_attn->self_v_idxs32 = inp_attn->mctx->build_input_v_idxs32(ctx0, ubatch);
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur;
    for (size_t iv = 0; iv < visits.size(); ++iv) {
        const auto & v = visits[iv];
        const int il = v.il;
        const int ip = v.ip;
        const auto & layer = model.layers[ip];

        if (iv <= LLAMA_MAX_LAYERS) {
            res->t_layer_inp[iv] = inpL;
        }

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                layer.attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (hparams.use_kq_norm) {
                // Llama4TextL2Norm
                Qcur = ggml_rms_norm(ctx0, Qcur, hparams.f_norm_rms_eps);
                Kcur = ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps);
                cb(Qcur, "Qcur_normed", il);
                cb(Kcur, "Kcur_normed", il);
            }
            if (v.pass > 0 && m.merge != LLAMA_LOOP_KV_MERGE_NONE) {
                const float w_old = m.merge == LLAMA_LOOP_KV_MERGE_MEAN ?
                    float(v.pass)/float(v.pass + 1) : m.merge_decay;
                Kcur = merge_kv(Kcur, inp_attn->get_k_idxs32(), inp_attn->mctx->get_k_storage(il),
                        inp_attn->self_k_rot[il], inp_attn->mctx->get_k_scale(il), w_old);
                Vcur = merge_kv(Vcur, inp_attn->get_v_idxs32(), inp_attn->mctx->get_v_storage(il),
                        inp_attn->self_v_rot[il], inp_attn->mctx->get_v_scale(il), w_old);
            }
            cur = build_attn(inp_attn,
                    layer.wo, layer.wo_b,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }
        if (iv + 1 == visits.size() && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = build_add_act(cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network (non-MoE)
        if (layer.ffn_gate_inp == nullptr) {

            cur = build_norm(ffn_inp,
                    layer.ffn_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    layer.ffn_up,   layer.ffn_up_b,
                    layer.ffn_gate, layer.ffn_gate_b,
                    layer.ffn_down, layer.ffn_down_b,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            // MoE branch
            cur = build_norm(ffn_inp,
                    layer.ffn_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, true,
                    hparams.expert_weights_scale,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                    il);
            cb(cur, "ffn_moe_out", il);
        }
        cur = build_add_act(cur, ffn_inp);
        cb(cur, "ffn_out", il);

        if (m.merge == LLAMA_LOOP_KV_MERGE_NONE || v.pass == 0) {
            cur = build_cvec(cur, il);
        }
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
