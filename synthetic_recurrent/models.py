"""Mamba and LSTM models used in the from-scratch experiments."""

from .lstm import LSTM


def make_model(args, vocab_size):
    if args.model == "lstm":
        return LSTM(
            embedding_dim=args.hidden_size,
            vocab_size=vocab_size,
            num_layers=args.layers,
            dropout_rate=args.dropout,
        )

    # Imported here so an LSTM run does not need the Mamba package.
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    try:
        from mamba_ssm.models.config_mamba import MambaConfig
    except ImportError:
        MambaConfig = None

    if MambaConfig is not None:
        config = MambaConfig(
            d_model=args.hidden_size,
            n_layer=args.layers,
            vocab_size=vocab_size,
            ssm_cfg={"d_state": args.state_dim},
        )
        return MambaLMHeadModel(config)

    return MambaLMHeadModel(
        d_model=args.hidden_size,
        n_layer=args.layers,
        vocab_size=vocab_size,
        ssm_cfg={"d_state": args.state_dim},
    )
