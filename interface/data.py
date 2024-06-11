import tensorflow as tf
from typing import Dict, List, Optional, Text, Tuple
import numpy as np
from matplotlib import colors
import matplotlib.pyplot as plt
from src.metrics import F1Score
import streamlit as st
import plotly.subplots as sp
import plotly.graph_objects as go

INPUT_FEATURES = [
    "mslp",
    "tp",
    "rel_hum",
    "lai",
    "biomes",
    "t2m_mean",
    "t2m_max",
    "swvl1",
    "lst_day",
    "ndvi",
    "pop_dens",
    "ws10",
    "lccs_class_1",
    "lccs_class_2",
    "lccs_class_3",
    "lccs_class_6",
    "lccs_class_7",
    "lccs_class_8",
    "mask",
]
OUTPUT_FEATURES = ["mask_next_0"]
tfrecord_file = "../data/seasFire.tfrecord"


def _get_features_dict1(
    sample_size: int,
    features: List[Text],
) -> Dict[Text, tf.io.FixedLenFeature]:
    """Creates a features dictionary for TensorFlow IO.

    Args:
      sample_size: Size of the input tiles (square).
      features: List of feature names.

    Returns:
      A features dictionary for TensorFlow IO.
    """
    sample_shape = [sample_size, sample_size]
    features = set(features)
    columns = [
        tf.io.FixedLenFeature(shape=sample_shape, dtype=tf.float32) for _ in features
    ]
    return dict(zip(features, columns))


def _get_features_dict2(
    sample_size: int, features: List[Text]
) -> Dict[Text, tf.io.FixedLenFeature]:
    sample_shape = [sample_size, sample_size]
    feature_dict = {}
    for feature in features:
        if feature == "direction":
            feature_dict[feature] = tf.io.FixedLenFeature(shape=[2], dtype=tf.float32)
        elif feature == "velocity":
            feature_dict[feature] = tf.io.FixedLenFeature(shape=[], dtype=tf.float32)
        else:
            feature_dict[feature] = tf.io.FixedLenFeature(
                shape=sample_shape, dtype=tf.float32
            )
    return feature_dict


def _parse_function_approach1(example):
    # Parse the input tf.Example proto using the dictionary above.
    feature_description = INPUT_FEATURES + OUTPUT_FEATURES
    feature_names = _get_features_dict1(128, feature_description)
    parsed_example = tf.io.parse_single_example(example, feature_names)

    inputs_list = [parsed_example[feature] for feature in INPUT_FEATURES]
    inputs = tf.stack(inputs_list, axis=-1)
    outputs = parsed_example["mask_next_0"]
    return inputs, outputs


def _parse_function_approach2(example):
    feature_description = INPUT_FEATURES + OUTPUT_FEATURES
    feature_names = _get_features_dict2(128, feature_description)
    parsed_example = tf.io.parse_single_example(example, feature_names)

    inputs_list = [parsed_example[feature] for feature in INPUT_FEATURES]
    inputs = tf.stack(inputs_list, axis=-1)

    direction = parsed_example["direction"]
    velocity = parsed_example["velocity"]

    return inputs, {"direction": direction, "velocity": velocity}


def load_dataset(file_path, batch_size=None, approach="Segmentation"):
    global OUTPUT_FEATURES
    dataset = tf.data.TFRecordDataset(filenames=file_path)
    if approach == "Segmentation":
        OUTPUT_FEATURES = ["mask_next_0"]
        dataset = dataset.map(_parse_function_approach1)
    else:
        OUTPUT_FEATURES = ["direction", "velocity"]
        dataset = dataset.map(_parse_function_approach2)
    # Create a dataset from the TFRecord file
    # Map the parsing function
    # Shuffle and batch
    if batch_size != None:
        dataset = dataset.shuffle(26686).batch(batch_size)
    else:
        dataset = dataset.shuffle(10000)
    return dataset


TITLES = INPUT_FEATURES + OUTPUT_FEATURES
n_rows = 5
n_features = len(TITLES)
CMAP = colors.ListedColormap(["black", "silver", "orangered"])
BOUNDS = [-1, -0.1, 0.001, 1]
NORM = colors.BoundaryNorm(BOUNDS, CMAP.N)


def plot_sample(test_image):
    num_features = test_image.shape[-1]

    num_columns = 6  # Set the number of columns to 6

    # Create a figure for the features, true mask, and predicted mask
    fig, axes = plt.subplots(3, num_columns)
    # plt.subplots_adjust(wspace=0.02, hspace=0.02)

    for i in range(num_features - 1):
        # Calculate the row and column indices for the subplot
        row = i // num_columns
        col = i % num_columns

        # Plot feature
        axes[row, col].imshow(test_image[..., i])
        axes[row, col].set_title(INPUT_FEATURES[i])
        axes[row, col].axis("off")
        axes[row, col].patch.set_facecolor("none")

    # Plot true mask
    # axes[num_features].imshow(true_mask, cmap=CMAP)
    # axes[num_features].set_title("True Mask")

    # # Plot predicted mask
    # axes[num_features + 1].imshow(predicted_mask, cmap=CMAP)
    # axes[num_features + 1].set_title("Predicted Mask")
    fig.tight_layout()
    st.pyplot(fig)
    return fig


def plot_masks(mask, true_mask, predicted_mask, threshold):
    predicted_mask = predicted_mask > threshold
    fig, axes = plt.subplots(1, 3)
    # plt.subplots_adjust(wspace=0.02, hspace=0.01)
    axes[0].imshow(mask, cmap=CMAP)
    axes[0].set_title("Mask")
    axes[0].axis("off")
    axes[1].imshow(true_mask, cmap=CMAP)
    axes[1].set_title("Next mask")
    axes[1].axis("off")
    axes[2].imshow(predicted_mask, cmap=CMAP)
    axes[2].set_title("Predicted Mask")
    axes[2].axis("off")
    st.pyplot(fig)
    return fig


def plot_cog_direction(mask, next_cog, predicted_cog, title=""):
    cog = center_of_gravity(mask)

    fig, axs = plt.subplots(1)

    # Plot mask
    # axs[0].imshow(mask, cmap="gray")
    # axs[0].set_title(title + " Mask")

    # Plot mask with direction arrow
    axs.imshow(mask, cmap=CMAP9)
    axs.scatter(cog[1], cog[0], c="r", s=3)
    # Plot direction arrow
    axs.arrow(
        cog[1],
        cog[0],
        next_cog[1],
        next_cog[0],
        color="blue",
        head_width=5,
        head_length=5,
    )
    axs.arrow(
        cog[1],
        cog[0],
        predicted_cog[1],
        predicted_cog[0],
        color="green",
        head_width=5,
        head_length=5,
    )

    axs.set_title(title + " Direction Arrow")
    # add legend
    legend = axs.legend(
        ["Center of Gravity", "True Direction", "Predicted Direction"],
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
    )
    st.pyplot(fig)
    return fig


def center_of_gravity(binary_matrix):
    """
    Calculates the center of gravity (centroid) of a binary matrix.

    Args:
        binary_matrix: A 2D numpy array with values 0 or 1.

    Returns:
        A tuple (row_center, col_center) representing the center of gravity.
    """

    row_sums = binary_matrix.sum(axis=1)
    col_sums = binary_matrix.sum(axis=0)
    total_mass = row_sums.sum()

    # Avoid division by zero
    #   row_centers = np.where(row_sums > 0, row_sums / total_mass * np.arange(len(row_sums)), 0)
    if total_mass == 0:
        print("zeror")
        return (0, 0)

    row_centers = np.where(
        total_mass != 0, row_sums / total_mass * np.arange(len(row_sums)), 0
    )
    col_centers = np.where(
        col_sums > 0, col_sums / total_mass * np.arange(len(col_sums)), 0
    )

    center_of_gravity = (row_centers.sum(), col_centers.sum())
    return center_of_gravity


def plot_velocity_direction(
    mask, true_direction, true_velocity, pred_direction, pred_velocity
):
    fig, ax = plt.subplots(figsize=(4, 4))

    print("this is ", pred_velocity)
    # Plot the mask
    ax.imshow(mask, cmap="gray", interpolation="none")

    # Ensure the direction vectors are properly formatted
    true_dir_rad = np.arctan2(
        true_direction[1], true_direction[0]
    )  # Convert to radians
    pred_dir_rad = np.arctan2(
        pred_direction[1], pred_direction[0]
    )  # Convert to radians

    # Plot the true velocity and direction
    ax.arrow(
        mask.shape[1] // 2,
        mask.shape[0] // 2,
        true_velocity * np.cos(true_dir_rad),
        true_velocity * np.sin(true_dir_rad),
        color="blue",
        head_width=5,
        head_length=5,
        label="True",
    )

    # Plot the predicted velocity and direction
    ax.arrow(
        mask.shape[1] // 2,
        mask.shape[0] // 2,
        pred_velocity * np.cos(pred_dir_rad),
        pred_velocity * np.sin(pred_dir_rad),
        color="red",
        head_width=5,
        head_length=5,
        label="Predicted",
    )

    # Add velocity values in the top corners
    ax.text(
        0.05,
        0.95,
        f"True Velocity: {true_velocity:.2f}",
        color="blue",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
    )
    ax.text(
        0.05,
        0.90,
        f"Predicted Velocity: {pred_velocity:.2f}",
        color="red",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
    )
    st.pyplot(fig)
    return fig


def load_model(filename, custom_objects=None):

    return tf.keras.models.load_model(filename, custom_objects=custom_objects)
