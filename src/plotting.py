import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from utils import select_variable_data, select_spatio_temporal_data
import xarray as xr


def hist_graph(
    dataset, variable_name, initial_timestep, timesteps, latitude, longitude
):
    """
    Desc
    ----
    Method to plot a histogram for a specific variable in a specific point in earth for a given time interval.

    Args
    ----
    dataset: xarray.Dataset
        * the dataset from which we want the selected variable
    variable name: string
        * name of the selected variable
    initial_timestep: int
        * value in the interval [0,965], where value represents the position of the date we want in the time array
        * shows from what 8-day period we want to extract the data
    timesteps: int
        * value in the interval [1,966]
        * shows for how many consecutive 8-days periods we want to extract the data
    latitude: int
        * vallue in the interval [0,719] where value represents the position of the latitude we want in the latitude array
    longitude: int
        * vallue in the interval [0,1439] where value represents the position of the longitude we want in the longitude array
    """

    plt.figure(figsize=(5, 3))
    select_spatio_temporal_data(
        select_variable_data(dataset, variable_name),
        initial_timestep,
        timesteps,
        latitude,
        longitude,
    ).plot.hist(color="#0f4c5c")
    plt.show()


def trend_graph(
    dataset, variable_name, initial_timestep, timesteps, latitude, longitude
):
    """
    Desc
    ----
    Method to plot a specific point in earth for specific time interval and variable.

    Args
    ----
    dataset: xarray.Dataset
        * the dataset from which we want the selected variable
    variable name: string
        * name of the selected variable
    initial_timestep: int
        * value in the interval [0,965], where value represents the position of the date we want in the time array
        * shows from what 8-day period we want to extract the data
    timesteps: int
        * value in the interval [1,966]
        * shows for how many consecutive 8-days periods we want to extract the data
    latitude: int
        * vallue in the interval [0,719] where value represents the position of the latitude we want in the latitude array
    longitude: int
        * vallue in the interval [0,1439] where value represents the position of the longitude we want in the longitude array
    """

    plt.figure(figsize=(10, 4))
    select_spatio_temporal_data(
        select_variable_data(dataset, variable_name),
        initial_timestep,
        timesteps,
        latitude,
        longitude,
    ).plot(linewidth=2, color="#5f0f40")
    plt.show()


def plot_graphs(
    dataset, variable_name, initial_timestep, timesteps, latitude, longitude, col_wrap=1
):
    """
    Desc
    ----
    Method to plot graphs for specific variables from the dataset.

    Args
    ----
    dataset: xarray.Dataset
        * the dataset from which we want the selected variable
    variable name: string
        * name of the selected variable
    initial_timestep: int
        * value in the interval [0,965], where value represents the position of the date we want in the time array
        * shows from what 8-day period we want to extract the data
    timesteps: int
        * value in the interval [1,966]
        * shows for how many consecutive 8-days periods we want to extract the data
    latitude: int
        * vallue in the interval [0,719] where value represents the position of the latitude we want in the latitude array
        * if we want all the latitudes, we set the value = -1
    longitude: int
        * vallue in the interval [0,1439] where value represents the position of the longitude we want in the longitude array
        * if we want all the longitudes, we set the value = -1
    col_wrap: int
        * how many graphs will be plotted i the same row
    """

    assert timesteps >= 1, "timesteps must be larger or equal to one"

    if (
        latitude == -1 and longitude == -1
    ):  # whole earth for a specific time interval and variable

        earth_graph(
            dataset,
            variable_name,
            initial_timestep,
            timesteps,
            latitude,
            longitude,
            col_wrap,
        )

    else:  # specific point in earth for specific time interval and variable

        # trend plot
        trend_graph(
            dataset, variable_name, initial_timestep, timesteps, latitude, longitude
        )
        plt.show()

        # histogram plot
        hist_graph(
            dataset, variable_name, initial_timestep, timesteps, latitude, longitude
        )
        plt.show()


def earth_graph(
    dataset,
    variable_name,
    initial_timestep,
    timesteps,
    latitude=-1,
    longitude=-1,
    col_wrap=1,
):
    """
    Desc
    ----
    Method to plot whole earth for specific variable for specific time interval.

    Args
    ----
    dataset: xarray.Dataset
        * the dataset from which we want the selected variable
    variable name: string
        * name of the selected variable
    initial_timestep: int
        * value in the interval [0,965], where value represents the position of the date we want in the time array
        * shows from what 8-day period we want to extract the data
    timesteps: int
        * value in the interval [1,966]
        * shows for how many consecutive 8-days periods we want to extract the data
    col_wrap: int
        *how many graphs will be plotted i the same row
    latitude: int
        * value = -1, that is whole earth
    longitude: int
        * value = -1, that is whole earth
    """

    if timesteps == 1:

        select_spatio_temporal_data(
            select_variable_data(dataset, variable_name),
            initial_timestep,
            timesteps,
            latitude,
            longitude,
        ).plot()
    else:

        select_spatio_temporal_data(
            select_variable_data(dataset, variable_name),
            initial_timestep,
            timesteps,
            latitude,
            longitude,
        ).plot(x="longitude", y="latitude", col="time", col_wrap=col_wrap)


def plot_correlation_matrix(
    dataset: xr.Dataset, initial_timestep: int, longitudes: float, latitudes: float
):

    dataset = select_spatio_temporal_data(
        dataset, initial_timestep, 1, latitudes, longitudes
    )
    df = dataset.to_dataframe()
    # exclude the time variable
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(12, 12))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", annot=False, fmt=".2f", linewidths=0.5)
    plt.title("Correlation matrix")
    plt.show()


def boxplot(
    dataset: xr.Dataset,
    var: str,
    initial_timestep: int,
    longitude: float,
    latitude: float,
):
    """
    Desc
    ----
    This function creates a boxplot of a variable at a given latitude and longitude

    Args
    ----
    dataset : xr.Dataset
        The dataset containing the variable
    var : str
        The variable to compute the mean
    longitude : float
        The longitude of the location
    latitude : float
        The latitude of the location
    initial_timestep : int
        The initial timestep
    timesteps : int
        The number of timesteps to consider
    """
    data = select_variable_data(
        select_spatio_temporal_data(
            dataset, initial_timestep, 1, latitude=latitude, longitude=longitude
        ),
        var,
    )

    if latitude == -1 and longitude == -1:
        sns.boxplot(data.to_dataframe())
        plt.title(f"Boxplot of {var} for the entire globe")
    else:
        sns.boxplot(data)
        plt.title(f"Boxplot of {var} at {longitude}, {latitude}")
    plt.show()


def pair_plots_subset(
    dataset: xr.Dataset,
    selected_variables: list,
    time: int,
    latitude_range: tuple,
    longitude_range: tuple,
):
    """
    Create pair plots for selected variables in the xarray Dataset for a specific time, latitude, and longitude range.

    Parameters:
    - dataset (xr.Dataset): The input xarray Dataset.
    - selected_variables (list): List of variables to include in the pair plots.
    - time (int): The specific time index.
    - latitude_range (tuple): Tuple specifying the latitude range (min, max).
    - longitude_range (tuple): Tuple specifying the longitude range (min, max).

    Returns:
    - None: The function displays the pair plots.
    """
    # Select subset of data based on time, latitude, and longitude
    subset_data = dataset[selected_variables].isel(
        time=time, latitude=slice(*latitude_range), longitude=slice(*longitude_range)
    )

    # Convert subset to pandas DataFrame
    df = subset_data.to_dataframe().reset_index()

    # Create pair plots using seaborn
    pair_plot = sns.pairplot(df, vars=selected_variables)

    # Display the pair plots
    plt.show()
