#!/usr/bin/env python
"""
Optimize a trained TF model via pruning and quantization.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--scaler", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--finetune-epochs", type=int, default=3)
    args = p.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    model = keras.models.load_model(args.model)
    scaler = joblib.load(args.scaler)

    df = pd.read_csv(args.data)
    feats = ["ra","dec","psfMag_u","psfMag_g","psfMag_r","psfMag_i","psfMag_z"]
    X = scaler.transform(df[feats].values.astype(np.float32)).reshape(len(df), len(feats), 1)

    try:
        import tensorflow_model_optimization as tfmot
        prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude
        end_step = int(np.ceil(len(X) / 256) * args.finetune_epochs)
        pruned_model = prune_low_magnitude(model, prune_schedule=tfmot.sparsity.keras.PolynomialDecay(0.0, 0.5, 0, end_step))
        pruned_model.compile(optimizer=keras.optimizers.Adam(1e-4),
                             loss="sparse_categorical_crossentropy", metrics=["accuracy"]
        )
        y_dummy = np.zeros((len(X),), dtype=np.int32)
        pruned_model.fit(X, y_dummy, epochs=args.finetune_epochs, batch_size=256, verbose=0)
        model = tfmot.sparsity.keras.strip_pruning(pruned_model)
    except Exception as e:
        print("Skipping pruning (tfmot not available):", e)

    model.save(outdir / "sdss_cnn_optimized.h5")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_f32 = converter.convert()
    (outdir / "sdss_cnn_f32.tflite").write_bytes(tflite_f32)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_dr = converter.convert()
    (outdir / "sdss_cnn_int8_dynamic.tflite").write_bytes(tflite_dr)

    def rep_data():
        for i in range(0, min(5000, len(X)), 128):
            yield [X[i:i+128].astype(np.float32)]
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_data
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_int8 = converter.convert()
    (outdir / "sdss_cnn_int8_full.tflite").write_bytes(tflite_int8)

if __name__ == "__main__":
    main()
