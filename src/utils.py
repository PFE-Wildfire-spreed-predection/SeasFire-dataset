"""_This module contains the utility functions that are used in the main notebook.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import xarray as xr
from scipy.stats import iqr
import zarr
import dask
import seaborn as sns
import pandas as pd
import rioxarray
from pathlib import Path
import pandas as pd
from scipy.interpolate import interp1d
import numpy as np
import tqdm

def select_spatio_temporal_data(dataset, initial_timestep, timesteps, latitude, longitude):
    '''
    Desc
    ----
    Method to select a subset of the cube.

    Args
    ----
    dataset: xarray.Dataset
        * the dataset from which we want the selected variable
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
    '''

    if(latitude == -1 and longitude == -1):
        return dataset.isel(time=slice(initial_timestep, initial_timestep+timesteps))
    
    return dataset.isel(time=slice(initial_timestep, initial_timestep+timesteps), latitude=latitude, longitude=longitude)


def select_variable_data(dataset, variable_name):
    '''
    Desc
    ----
    Method to select a particular variable (such as relaive humidity, windspeed, sst etc)
    from the DataCube.

    Args
    dataset: xarray.Dataset
        * the dataset from which we want the selected variable
    variable name: string
        * name of the selected variable
    '''

    return dataset[variable_name]

def earth_graph(dataset, variable_name, initial_timestep, timesteps, latitude=-1, longitude=-1, col_wrap=1):
    '''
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
    '''

    if (timesteps==1):

        select_spatio_temporal_data(select_variable_data(dataset, variable_name),
                                    initial_timestep,
                                    timesteps,
                                    latitude,
                                    longitude).plot()
    else:

        select_spatio_temporal_data(select_variable_data(dataset, variable_name),
                                    initial_timestep,
                                    timesteps,
                                    latitude,
                                    longitude).plot(x="longitude",
                                                    y="latitude",
                                                    col="time",
                                                    col_wrap=col_wrap)


def trend_graph(dataset, variable_name, initial_timestep, timesteps, latitude, longitude):
    '''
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
    '''
    
    plt.figure(figsize=(10, 4))
    select_spatio_temporal_data(select_variable_data(dataset, variable_name), 
                                initial_timestep, 
                                timesteps, 
                                latitude, 
                                longitude).plot(linewidth=2, color='#5f0f40')
    plt.show()

def hist_graph(dataset, variable_name, initial_timestep, timesteps, latitude, longitude):
    '''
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
    '''
    
    plt.figure(figsize=(5, 3))
    select_spatio_temporal_data(select_variable_data(dataset, variable_name), 
                                initial_timestep, 
                                timesteps, 
                                latitude, 
                                longitude).plot.hist(color='#0f4c5c')
    plt.show()  

def plot_graphs(dataset, variable_name, initial_timestep, timesteps, latitude, longitude, col_wrap=1):
    '''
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
    '''

    assert timesteps >= 1, 'timesteps must be larger or equal to one'

    if(latitude == -1 and longitude == -1): #whole earth for a specific time interval and variable

        earth_graph(dataset, variable_name, initial_timestep, timesteps, latitude, longitude, col_wrap)

    else:  # specific point in earth for specific time interval and variable

        #trend plot
        trend_graph(dataset, variable_name, initial_timestep, timesteps, latitude, longitude)
        plt.show()

        #histogram plot
        hist_graph(dataset, variable_name, initial_timestep, timesteps, latitude, longitude)
        plt.show()
        
def get_bounding_box_max_min_lat_long_values(country_name, df_bounding_boxes):
    """
    Desc
        Get the minimum and maximum latitude and longitude values for a specified country.

    Args:
        country_name (str): The name of the country for which bounding box values are needed.
        df_bounding_boxes (pd.DataFrame): A DataFrame containing bounding box information for multiple countries.

    Returns:
        min_long (float): The minimum longitude value for the specified country.
        min_lat (float): The minimum latitude value for the specified country.
        max_long (float): The maximum longitude value for the specified country.
        max_lat (float): The maximum latitude value for the specified country.
    """
    # Get min of lat and long for the country
    min_long = df_bounding_boxes[df_bounding_boxes['country'] == country_name]['longmin']
    min_lat = df_bounding_boxes[df_bounding_boxes['country'] == country_name]['latmin']
    # Get max of lat and long for the country
    max_long = df_bounding_boxes[df_bounding_boxes['country'] == country_name]['longmax']
    max_lat = df_bounding_boxes[df_bounding_boxes['country'] == country_name]['latmax']
    return  min_long, min_lat, max_long, max_lat

def get_xarray_dataset(path_to_dataset='SeasFire.zarr'):
    """
    Desc:
        Get an xarray Dataset from the specified source.

    Args:
        path_to_dataset (str, optional): The path or URL to the zarr dataset. Default is 'SeasFire.zarr'.

    Returns:
        xr.Dataset: An xarray Dataset loaded from the specified source.
    """
    ds = xr.open_zarr(Path(path_to_dataset))
    return ds

def get_location_names(path_to_bounding_boxes_dataset='../data/country-boundingboxes.csv'):
    """
    Desc:
        Get a list of country/location names and a DataFrame containing bounding box information.

    Args:
        path_to_bounding_boxes_dataset (str, optional): The path to the CSV file containing bounding box information.
            Default is '../data/country-boundingboxes.csv'.

    Returns:
        list: A list of country/location names.
        pd.DataFrame: A DataFrame containing bounding box information for multiple countries.
    """
    df_bounding_boxes = pd.read_csv(path_to_bounding_boxes_dataset)
    country_names_list = df_bounding_boxes['country'].to_list()
    return country_names_list, df_bounding_boxes

def get_clipped_xarray_dataset(ds, country_name, df_bounding_boxes):
    """
    Desc:
        Clip an xarray Dataset by specifying the bounding box using country/location information.

    Args:
        ds (xr.Dataset): The input xarray Dataset to be clipped.
        country_name (str): The name of the country or location to determine the bounding box.
        df_bounding_boxes (pd.DataFrame): A DataFrame containing bounding box information for multiple countries.

    Returns:
        xr.Dataset: The clipped xarray Dataset based on the specified bounding box for the given country.
    """
    # Set the CRS code (Coordinate Reference System)
    dsc = ds.rio.write_crs(4326)  # Need to specify this as Ilektra mentioned

    # Get the minimum and maximum latitude and longitude values for the country
    min_long, min_lat, max_long, max_lat = get_bounding_box_max_min_lat_long_values(country_name, df_bounding_boxes)

    # Clip the dataset
    ds_clipped = dsc.rio.clip_box(minx=min_long, miny=min_lat, maxx=max_long, maxy=max_lat)

    return ds_clipped


# For processing the data
def missing_data(dataset: xr.Dataset) -> pd.DataFrame:
    """
    Identify missing values in each variable of an xarray Dataset and return a DataFrame.

    Parameters:
    - dataset (xr.Dataset): The input xarray Dataset.

    Returns:
    - pd.DataFrame: A DataFrame containing information about missing values for each variable.
    """
    variables = list(dataset.data_vars)

    # Use list comprehension for efficiency
    missing_data_info = [{'Variable': var, 'Missing Values': dataset[var].isnull().sum().compute().item(),
                          'Percentage Missing': (dataset[var].isnull().sum().compute().item() / dataset[var].size) * 100} 
                         for var in variables]

    # Create a DataFrame from the list of dictionaries
    missing_data_df = pd.DataFrame(missing_data_info)

    return missing_data_df

def outliers(dataset: xr.Dataset, variables: list) -> pd.DataFrame:
    """
    Identify outliers in each variable of an xarray Dataset and return a DataFrame.

    Parameters:
    - dataset (xr.Dataset): The input xarray Dataset.
    - variables (list): List of variables to calculate outliers.

    Returns:
    - pd.DataFrame: A DataFrame containing information about outliers for each variable.
    """
    outliers_info = []

    for var in variables:
        data = dataset[var].values.flatten()
        data = data[~np.isnan(data)]

        # Calculate the lower and upper bounds for outliers using scipy.stats.iqr
        lower_bound = np.percentile(data, 25) - 1.5 * iqr(data)
        upper_bound = np.percentile(data, 75) + 1.5 * iqr(data)

        # Identify outliers using NumPy boolean indexing
        outliers_count = np.sum((data < lower_bound) | (data > upper_bound))

        outliers_info.append((var, outliers_count, lower_bound, upper_bound))

    # Create a DataFrame from the list of tuples
    outliers_df = pd.DataFrame(outliers_info, columns=['Variable', 'Outliers Count', 'Lower Bound', 'Upper Bound'])

    return outliers_df

def get_outliers(dataset: xr.Dataset, variables: list) -> pd.DataFrame:
    """
    Identify outliers in each variable of an xarray Dataset and return a DataFrame.

    Parameters:
    - dataset (xr.Dataset): The input xarray Dataset.
    - variables (list): List of variables to calculate outliers.

    Returns:
    - pd.DataFrame: A DataFrame containing information about outliers for each variable.
    """
    outliers_info = []
    for var in variables:
        data = dataset[var]
        dims = data.dims
        data = data.chunk({dim: -1 for dim in dims})
        Q1, Q3 = data.quantile([0.25, 0.75])
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = (
            xr.where((data < lower_bound) | (data > upper_bound), 1, 0)
            .sum()
            .compute(scheduler="threads")
        )
        
        total_points = data.size
        outlier_percentage = (outliers.item() / total_points) * 100

        outliers_info.append(
            (
                var,
                outliers.item(),
                outlier_percentage
            )
        )
    outliers_df = pd.DataFrame(
        outliers_info,
        columns=["Variable", "Outliers Count", "Outliers Percentage"],
    )

    return outliers_df

def calculate_mean(dataset: xr.Dataset, variables: list, longitude: float, latitude: float, dims: list = None):
    '''
    Calculate the mean of specified variables at a given latitude and longitude.

    Parameters
    ----------
    dataset : xr.Dataset
        The dataset containing the variables.
    variables : list
        List of variables for which to compute the mean.
    longitude : float
        The longitude of the location.
    latitude : float
        The latitude of the location.
    dims : list, optional
        The dimensions along which to calculate the mean. Default is None.

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the mean values of the specified variables at the specified location.
    '''
    Means = []
    for var in variables:
        # Select spatio-temporal data for the specified location
        data = select_variable_data(select_spatio_temporal_data(dataset, 0, -1, latitude=latitude, longitude=longitude), var)

        # Calculate the mean along the specified dimensions
        mean_result = data.mean(dim=dims).compute().values
        Means.append((var, longitude, latitude, mean_result))

    # Create a DataFrame
    df = pd.DataFrame(Means, columns=['Variable', 'Longitude', 'Latitude', 'Mean'])

    return df

def temporal_interpolation(dataset, variables: list, method='linear', dim='time'):
    """
    Perform temporal interpolation to fill missing data in an xarray Dataset.

    Args:
        dataset (xr.Dataset): The input xarray Dataset with missing data.
        variables (list): List of variables to interpolate.
        method (str, optional): The interpolation method. Default is 'linear'.
        dim (str, optional): The dimension along which to perform interpolation. Default is 'time'.

    Returns:
        xr.Dataset: The xarray Dataset with missing values filled using temporal interpolation.
    """
    # Iterate over variables in the dataset and interpolate along the specified dimension
    interpolated_dataset = dataset.copy()
    for var in variables:
        # Use interpolate_na on the DataArray for linear interpolation
        data = select_variable_data(dataset, var)
        # repeat till all the missing values are filled
        iter_count = 0
        while  iter_count < 300:
            iter_count += 1
            data = data.interpolate_na(dim=dim, method=method, limit=None)
        interpolated_dataset[var] = data

    return interpolated_dataset

def interpolate_missing_data(dataset: xr.Dataset, var: str):
    """
    Desc
    ----
    This function interpolates the missing values in a variable in the dataset over the latitude, longitude and time dimensions

    Args
    ----
    dataset : xr.Dataset
        The dataset containing the variable
    var : str
        The dataset variable to replace the missing values
    """
    data = select_variable_data(dataset, var)
    print(var)
    # check if the variable has latitude dimension
    if "latitude" in data.dims:
        data = data.chunk({"latitude": -1})
        data = data.sortby("latitude").interpolate_na(dim="latitude")
    # check if the variable has longitude dimension
    if "longitude" in data.dims:
        data = data.chunk({"longitude": -1})
        data = data.sortby("longitude").interpolate_na(dim="longitude")
    if "time" in data.dims:
        data = data.chunk({"time": -1})
        data = data.sortby("time").interpolate_na(dim="time").compute()
    data = data.fillna(0).compute()

    return data


def winsorize_xarray_IQR(
    dataset: xr.Dataset, variables: list, iqr_multiplier: float = 1.5
) -> xr.Dataset:
    """
    Winsorizes outliers in specified variables of an xarray Dataset based on IQR.

    Args:
        dataset: The xarray Dataset containing the data.
        variables: A list of variables to winsorize.
        iqr_multiplier: A factor multiplied by the IQR to define the winsorization window.

    Returns:
        A new xarray Dataset with winsorized data.
    """

    for var in variables:
        data = dataset[var]
        dims = data.dims
        data = data.chunk({dim: -1 for dim in dims})
        Q1 = data.quantile(0.25).compute().item()
        Q3 = data.quantile(0.75).compute().item()
        IQR = Q3 - Q1

        # Define lower and upper bounds based on IQR and multiplier
        lower_bound = Q1 - iqr_multiplier * IQR
        upper_bound = Q3 + iqr_multiplier * IQR

        # Replace only values outside the bounds
        dataset[var] = data.where(data < lower_bound, lower_bound)
        dataset[var] = data.where(data > upper_bound, upper_bound)
    return dataset
