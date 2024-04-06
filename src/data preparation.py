import xarray as xr
import numpy as np
import os
import tensorflow as tf
import inspect

from utils import *

ds_path = "./data/SeasFireCube_1deg.zarr"
target_dir = "./data/tf_dataset"

list_feature = ['fcci_ba', 'gfed_ba', 'combained_ba', 'fire_mask', 'mslp', 'tp', 'vpd',
                'sst', 't2m_mean', 'ssr', 'swvl1', 'lst_day', 'ndvi', 'pop_dens',]

labels = ['fcci_ba', 'gfed_ba', 'combained_ba', 'fire_mask']
features = ['mslp', 'tp', 'vpd', 'sst', 't2m_mean', 'ssr', 'swvl1', 'lst_day', 'ndvi', 'pop_dens']
year = ['2011', '2012', '2013', '2014', '2015', '2016', '2017', '2018', '2019', '2020', '2021']
shift_list = [0, 1, 2]
target_source = 'fire_mask'

def combine_burned_areas(ds):
    # combine fcci ba and gfed ba
    fcci = ds.fcci_ba
    gfed = ds.gfed_ba
    
    # chek the gfed have nul values
    mask = np.isnan(gfed)
    
    # remplace the nan with value from the fcci ba
    combained_mask = gfed.where(~mask, other=fcci)
    
    # avrage the values at comun place
    mean_mask = (gfed + fcci ) / 2
    
    final_ba = combained_mask.where(mask, other=mean_mask)
    
    # get the binary mask
    final_mask = get_mask(ds, final_ba)
    
    # add final mask amd final burned area to the dataset
    ds['combained_ba'] = final_ba
    ds['fire_mask'] = final_mask

def get_mask(ds, burned_area):
    # Create mask
    temp = burned_area.where(burned_area > 0, 0)
    mask = temp.where(temp == 0, 1)
    return mask

def select_feature(ds, list_feature):
    # Select features
    ds = ds[list_feature]
    return ds

def serialize_example(inputs, target):
    # Create a dictionary mapping the feature name to the tf.Example-compatible data type.
    feature = {
        'inputs': tf.train.Feature(float_list=tf.train.FloatList(value=inputs.flatten())),
        'target': tf.train.Feature(float_list=tf.train.FloatList(value=target.flatten()))
    }
    
    # Create a Features message using tf.train.Example.
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()

def write_tfrecord_file(dataset, filename):
    # Write TFRecord file
    with tf.io.TFRecordWriter(filename) as writer:
        for inputs, target in dataset:
            example = serialize_example(inputs, target)
            writer.write(example)

def Create_tf_dataset(data):
    fn_name = inspect.currentframe().f_code.co_name
    print(f"{fn_name} | Starting creation of shifted dataset...")

    # Define target source directory and create if not exists
    target_src_dir = os.path.join("./data", target_source)
    os.makedirs(target_src_dir, exist_ok=True)

    # Get folder name function
    get_dir_name = lambda days: os.path.join(target_src_dir, f"{days}_days_dataset")
    folders = []

    # Iterate over shift list
    for shift in shift_list:
        print("-------------------------------------------------------")

        # Create folder for current shift value
        shift_days = shift * 8
        name = str(shift_days) if shift_days in range(10) else str(shift_days)
        folder = get_dir_name(days=name)
        os.makedirs(name=folder, exist_ok=True)
        folders.append(folder)
        print(f"{fn_name} | Store {shift_days} days shifted data in {folder}")

        # Create shifted dataset for drivers and targets
        ds_1 = data[features].isel(time=slice(0, 966 - shift))
        ds_2 = data[labels].isel(time=slice(shift, 966))

        # Align targets time coordinate to drivers
        if shift != 0:
            ds_2["time"] = ds_1["time"]

        # Merge shifted datasets
        merged = xr.merge([ds_1, ds_2], join="outer")

        # Extract values from xarray Dataset
        input_tensors = [merged[feature].values for feature in features]
        target_tensors = [merged[label].values for label in labels]

        # Stack input variables into an 11x128x128 tensor
        inputs_stacked = np.stack(input_tensors, axis=0)

        # Save TFRecord file
        tfrecord_file_path = os.path.join(folder, "shifted_dataset.tfrecord")
        write_tfrecord_file(zip(inputs_stacked, target_tensors), tfrecord_file_path)

        print(f"{fn_name} | Saved shifted dataset to {tfrecord_file_path}")

    print("-------------------------------------------------------")



def main():
    # Load the dataset
    ds = xr.open_zarr(ds_path)

    # Combine burned areas
    combine_burned_areas(ds)
    
    # data reduction
    ds = select_feature(ds, list_feature)

    # store the dataset
    ds.to_zarr("./data/dataset.zarr")
    
    # shift dataset
    Create_tf_dataset(ds)


if __name__ == "__main__":
    main()
