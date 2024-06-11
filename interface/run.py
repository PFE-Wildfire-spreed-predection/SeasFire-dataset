import streamlit as st
import pandas as pd
import numpy as np
import interface.data as ld
from src.metrics import *

# st.set_page_config(layout="wide")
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
# Title
st.title("Wildfire propagation prediction")

# Sidebar
st.sidebar.title("Settings")
st.sidebar.subheader("Approach")
approach = st.sidebar.radio("Select approach", ("", "Segmentation", "Regression"))
if approach == "":
    st.write("Please select an approach")
elif approach == "Segmentation":
    st.sidebar.subheader("Segmentation model")
    segmentation_model = st.sidebar.selectbox(
        "Select segmentation model",
        ("Unet", "Segnet", "Attention Unet", "Attention Segnet"),
    )
    # Load data
    data = ld.load_dataset("../data/testset.tfrecord", approach="Segmentation")
    # test = data.shuffle(14).take(1)
    # image, ground_truth = next(iter(test))

    data_list = list(data.as_numpy_iterator())
    sample_ids = [f"Sample {i}" for i in range(len(data_list))]
    sample_id = st.sidebar.selectbox("Select sample", sample_ids)
    sample_index = int(sample_id.split(" ")[-1])  # Get the index from the sample id
    image, ground_truth = data_list[sample_index]  # Get the selected sample
    if segmentation_model == "Unet":
        model = ld.load_model(
            "../models/attunet_model.keras", custom_objects={"F1Score": F1Score()}
        )
        # Predict the mask
        predicted_mask = model.predict(image[np.newaxis, ...])[0]
        fig = ld.plot_sample(image)
        fig = ld.plot_masks(image[..., -1], ground_truth, predicted_mask, 0.5)
    elif segmentation_model == "Segnet":
        model = ld.load_model(
            "../models/segnet_model.keras", custom_objects={"F1Score": F1Score()}
        )
        # Predict the mask
        predicted_mask = model.predict(image[np.newaxis, ...])[0]
        fig = ld.plot_sample(image)
        fig = ld.plot_masks(image[..., -1], ground_truth, predicted_mask, 0.5)
    elif segmentation_model == "Attention Unet":
        model = ld.load_model(
            "../models/attunet_model.keras", custom_objects={"F1Score": F1Score()}
        )
        # Predict the mask
        predicted_mask = model.predict(image[np.newaxis, ...])[0]
        fig = ld.plot_sample(image)
        fig = ld.plot_masks(image[..., -1], ground_truth, predicted_mask, 0.5)
    elif segmentation_model == "Attention Segnet":
        model = ld.load_model(
            "../models/attsegnet_model.keras", custom_objects={"F1Score": F1Score()}
        )
        # Predict the mask
        predicted_mask = model.predict(image[np.newaxis, ...])[0]
        fig = ld.plot_sample(image, ground_truth, 0.5)
        fig = ld.plot_masks(image[..., -1], ground_truth, predicted_mask, 0.5)
    # elif segmentation_model = ""

elif approach == "Regression":
    st.sidebar.subheader("Regression model")
    regression_model = st.sidebar.selectbox(
        "Select regression model", ("CNN model", "CNN with Attention model")
    )
    # Load data
    data = ld.load_dataset(
        "../data/testset_cog_velocity.tfrecord", approach="Regression"
    )
    # test = data.shuffle(14).take(1)
    # image, ground_truth = next(iter(test))
    data_list = list(data.as_numpy_iterator())
    sample_ids = [f"Sample {i}" for i in range(len(data_list))]
    sample_id = st.sidebar.selectbox("Select sample", sample_ids)
    sample_index = int(sample_id.split(" ")[-1])  # Get the index from the sample id
    image, ground_truth = data_list[sample_index]  # Get the selected sample
    custom_objects = {
        "root_mean_squared_error": root_mean_squared_error,
        "r_squared": r_squared,
        "regression_accuracy": regression_accuracy,
        "regression_precision": regression_precision,
    }
    if regression_model == "CNN model":
        model = ld.load_model(
            "../models/CNN_Direction_Velocity_CNN.keras", custom_objects=custom_objects
        )
        # Predict the mask
        prediction = model.predict(image[np.newaxis, ...])
        fig = ld.plot_sample(image)
        fig = ld.plot_cog_direction(
            image[..., -1],
            ground_truth["direction"],
            prediction[0][0],
        )
    elif regression_model == "CNN with Attention model":
        model = ld.load_model(
            "../models/Direction_Velocity_CNN_Attention_Trained.keras",
            custom_objects=custom_objects,
        )
        # Predict the mask
        prediction = model.predict(image[np.newaxis, ...])
        fig = ld.plot_sample(image)
        fig = ld.plot_cog_direction(
            image[..., -1],
            ground_truth["direction"],
            prediction[0][0],
        )
