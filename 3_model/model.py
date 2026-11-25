"""Dual-branch model for AFDW concentration estimation (single ~4.0M-parameter
network). Identical architecture to the released pipeline.

build_variant("x0x1") is the proposed model; "x0" / "x1" are the single-branch
ablations (Table 3).
"""
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.layers import (
    Concatenate, Conv1D, Conv2D, Dense, Dropout,
    GlobalAveragePooling1D, GlobalAveragePooling2D,
    Input, MaxPool1D, MaxPool2D, Multiply, Reshape,
)
from tensorflow.keras.models import Model

from config import BEST_PARAMS, MODEL_BASE_PARAMS

tf.get_logger().setLevel("ERROR")


def set_seed(seed):
    random.seed(int(seed)); np.random.seed(int(seed)); tf.random.set_seed(int(seed))
    try:
        tf.keras.utils.set_random_seed(int(seed))
    except AttributeError:
        pass


def _params(overrides=None):
    p = dict(BEST_PARAMS)
    if overrides:
        p.update(overrides)
    for k in MODEL_BASE_PARAMS:
        p[k] = int(p[k])
    p["dropout"] = float(p["dropout"]); p["lr"] = float(p["lr"])
    return p


def build_x0_encoder(input_shape0, p):
    input_ = Input(shape=input_shape0, name="x0_input")

    def dense_block(t):
        for k in ("x0_dense1", "x0_dense2", "x0_dense3", "x0_dense4"):
            t = Dense(p[k], activation="relu")(t)
        return t

    merged = Dropout(p["dropout"])(Concatenate()([dense_block(input_), dense_block(input_)]))

    def conv_block(t):
        t = MaxPool1D()(Conv1D(p["x0_conv1"], 3, activation="relu", padding="same")(t))
        t = MaxPool1D()(Conv1D(p["x0_conv2"], 3, activation="relu", padding="same")(t))
        t = Conv1D(p["x0_conv3"], 3, activation="relu", padding="same")(t)
        t = Conv1D(p["x0_conv4"], 3, activation="relu", padding="same")(t)
        gap = GlobalAveragePooling1D()(t)
        a = Dense(p["x0_attn_hidden"], activation="relu")(gap)
        a = Dense(p["x0_attn_channels"], activation="sigmoid")(a)
        ai = t
        if p["x0_attn_channels"] != p["x0_conv4"]:
            ai = Conv1D(p["x0_attn_channels"], 1, activation="relu", padding="same")(ai)
        att = Multiply()([ai, Reshape((1, p["x0_attn_channels"]))(a)])
        att = Dense(p["x0_proj"], activation="relu")(att)
        return Concatenate()([t, att])

    out = GlobalAveragePooling1D()(Concatenate()([conv_block(merged), conv_block(merged)]))
    return Model(input_, out, name="x0_encoder")


def build_x1_encoder(input_shape1, p):
    input_ = Input(shape=input_shape1, name="x1_input")

    def conv_block(t):
        t = MaxPool2D()(Conv2D(p["x1_conv1"], (3, 3), activation="relu", padding="same")(t))
        t = MaxPool2D()(Conv2D(p["x1_conv2"], (3, 3), activation="relu", padding="same")(t))
        t = Conv2D(p["x1_conv3"], (3, 3), activation="relu", padding="same")(t)
        t = Conv2D(p["x1_conv4"], (3, 3), activation="relu", padding="same")(t)
        gap = GlobalAveragePooling2D()(t)
        a = Dense(p["x1_attn_hidden"], activation="relu")(gap)
        a = Dense(p["x1_attn_channels"], activation="sigmoid")(a)
        ai = t
        if p["x1_attn_channels"] != p["x1_conv4"]:
            ai = Conv2D(p["x1_attn_channels"], (1, 1), activation="relu", padding="same")(ai)
        att = Multiply()([ai, Reshape((1, 1, p["x1_attn_channels"]))(a)])
        att = Dense(p["x1_proj"], activation="relu")(att)
        return Concatenate()([t, att])

    out = GlobalAveragePooling2D()(Concatenate()([conv_block(input_), conv_block(input_)]))
    return Model(input_, out, name="x1_encoder")


def _compile(model, p):
    model.compile(optimizer=optimizers.Adam(learning_rate=p["lr"]), loss="mae",
                  metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse"), "mae"])
    return model


def build_variant(kind, shape0, shape1, overrides=None):
    """kind in {'x0x1' (proposed), 'x0', 'x1'}."""
    p = _params(overrides)
    if kind == "x0":
        enc = build_x0_encoder(shape0, p)
        out = Dense(1, name="regression_output")(enc.output)
        return _compile(Model(enc.input, out, name="x0_only"), p)
    if kind == "x1":
        enc = build_x1_encoder(shape1, p)
        out = Dense(1, name="regression_output")(enc.output)
        return _compile(Model(enc.input, out, name="x1_only"), p)
    if kind == "x0x1":
        x0, x1 = build_x0_encoder(shape0, p), build_x1_encoder(shape1, p)
        c = Concatenate(name="x0x1_concat")([x0.output, x1.output])
        gate = Dense(int(c.shape[-1]), activation="sigmoid", name="fusion_gate")(c)
        out = Dense(1, name="regression_output")(Multiply(name="gated_features")([c, gate]))
        return _compile(Model([x0.input, x1.input], out, name="x0x1_gated_fusion"), p)
    raise ValueError("kind must be x0x1, x0, or x1")
