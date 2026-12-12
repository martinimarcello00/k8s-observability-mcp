"""The versions of Orcrist, apart from the model so that they can be listed without torch (see model.py for what
the names mean: the macro area, then the version inside it)."""
VERSIONS = {
    # condition: "plain", one learned vector per service; "type+instance", e_type + e_instance, the instance part
    # dropped in training with probability INSTANCE_DROPOUT so that what services of a technology share goes in e_type;
    # "onehot", the service's one-hot. prior: "standard" N(0, I), or "service" p(z | e_s) = N(mu(e_s), sigma(e_s))
    "AA": {"condition": "plain", "prior": "standard"},  # the reference conditional VAE
    "AB": {"condition": "type+instance", "prior": "standard"},  # + the technology of the service
    "AC": {"condition": "type+instance", "prior": "service"},  # + the service's own prior
    "AD": {"condition": "onehot", "prior": "service"},  # AC with a one-hot in place of the embedding (ablation)
    # clip: the encoder reads each value within the range the service had in training, so the state is always one that
    # healthy data give; the score compares the decoder with the true value. Without it a value far out of range sends the
    # encoder where it was never trained, and the healthy features of the service are blamed with the broken one
    "AE": {"condition": "type+instance", "prior": "service", "clip": True},  # AC + clip: what AC-TM is compared with
    # traces: the service's trace features (inputs.TRACE) are observed too, in the same encoder and decoder
    "AC-TM": {"condition": "type+instance", "prior": "service", "clip": True, "traces": True},
    # fusion "hel": one encoder for the metrics and one for the traces, their Gaussians of z fused by the HELVAE fusion
    # (Hellinger, Vo & Valera 2026): sharp where they agree, wide where they disagree; a missing expert is left out
    "AC-TM-HEL": {"condition": "type+instance", "prior": "service", "clip": True, "traces": True, "fusion": "hel"},
    # fusion "poe": the same two encoders, their Gaussians multiplied with the service's prior (MVAE): the most confident
    # expert leads; a missing expert is left out, the prior is always there
    "AC-TM-PoE": {"condition": "type+instance", "prior": "service", "clip": True, "traces": True, "fusion": "poe"},
}
