import xarray as xr
import numpy as np
import tensorflow as tf
from skimage.measure import label
import os


def mask_data(data, threshold):
    return data > threshold


def crop_data(data, lat: tuple, long: tuple):
    if isinstance(data, xr.DataArray):
        return data.isel(
            latitude=slice(lat[0], lat[1]), longitude=slice(long[0], long[1])
        ).compute()
    else:
        # If data is a NumPy array, perform slicing directly
        return data[lat[0] : lat[1], long[0] : long[1]]


def cluster_fires(ba_mask):
    """
    Clusters the fires in the given binary mask.

    Parameters:
    ba_mask (ndarray): Binary mask representing the fires.

    Returns:
    labeled_mask (ndarray): Labeled mask where each fire cluster is assigned a unique label.
    num_clusters (int): Number of fire clusters found in the mask.
    """
    return label(ba_mask, connectivity=2, return_num=True)


def bbox(img):
    a = np.where(img != 0)
    bbox = np.min(a[0]), np.max(a[0]), np.min(a[1]), np.max(a[1])
    return bbox


def check_future_fire_mask(masks: xr.DataArray, instant, bbox, threshold):
    minr, maxr, minc, maxc = bbox
    future_masks = masks[instant + 1 : threshold + 1, minr:maxr, minc:maxc]

    # Check if any of the future masks is all zeros
    if np.any(np.all(future_masks == 0, axis=(1, 2))):
        return False

    return True


def pad_bbox(bbox, dim=16):
    minr, maxr, minc, maxc = bbox
    difr = dim - (maxr - minr)
    difc = dim - (maxc - minc)
    minr = minr - difr // 2
    minc = minc - difc // 2
    maxr = maxr + difr // 2 + difr % 2
    maxc = maxc + difc // 2 + difc % 2
    return minr, maxr, minc, maxc


def get_fires(
    masks,
    instant,
    fire_labels,
    num_fires,
    min_size=100,
    dim=16,
    future_threshold=1,
    padded=False,
):
    fires = []

    for i in range(1, num_fires + 1):
        fire = fire_labels == i
        # check the size
        if np.sum(fire) >= min_size:
            minr, maxr, minc, maxc = bbox(fire)
            # check if the fire is present in the next insatant
            valid_mask = check_future_fire_mask(
                masks, instant, (minr, maxr, minc, maxc), future_threshold
            )
            if valid_mask:
                if padded:
                    minr, maxr, minc, maxc = pad_bbox((minr, maxr, minc, maxc), dim)
                fires.append((minr, maxr, minc, maxc))
    return fires


def select_feature(ds, list_feature):
    # Select features
    ds = ds[list_feature]
    return ds


def main(input_file, output_file, list_feature, values=None):
    # Load the dataset
    ds = xr.open_zarr(input_file)

    # data reduction
    ds = select_feature(ds, list_feature)
    ds = ds.sel(time=slice("2001-01-01", "2001-02-01"))

    gwis_ba = ds["gwis_ba"]

    # Calculate the mean value of gwis_ba
    mean_val_gwis = gwis_ba.mean().values

    # Compute the mask based on gwis_ba
    mask_gwis = mask_data(gwis_ba, mean_val_gwis)

    fm_gwis, num_fire_gwis = cluster_fires(mask_gwis.isel(time=0))

    # get fire
    fires = get_fires(
        mask_gwis,
        0,
        fm_gwis,
        num_fire_gwis,
        min_size=0,
        dim=32,
        future_threshold=8,
        padded=True,
    )
    print(fires)

    # Create a dictionary with the data
    data_dict = {}
    for feature in list_feature:
        data_dict[feature] = ds[feature].values

    # create a tfrecord writer
    with tf.io.TFRecordWriter(output_file) as writer:
        for fire in fires:
            # get the data for the fire
            fire_data = {}
            for feature in list_feature:
                fire_data[feature] = crop_data(data_dict[feature], fire[:2], fire[2:])

            # Create a feature dictionary
            feature_dict = {}
            for key, value in fire_data.items():
                feature_dict[key] = tf.train.Feature(
                    float_list=tf.train.FloatList(value=value.flatten())
                )

            # Create a feature for the fire mask
            feature_dict["mask_gwis"] = tf.train.Feature(
                float_list=tf.train.FloatList(
                    value=mask_gwis.isel(time=0)[
                        fire[0] : fire[1], fire[2] : fire[3]
                    ].values.flatten()
                )
            )

            # Create a feature for the fire bbox
            feature_dict["bbox"] = tf.train.Feature(
                int64_list=tf.train.Int64List(value=fire)
            )

            # Create a tf example
            example = tf.train.Example(features=tf.train.Features(feature=feature_dict))

            # Write the example to the file
            writer.write(example.SerializeToString())


if __name__ == "__main__":
    # Path to input and output files
    input_file = "./data/SeasFireCube_v3_cleaned.zarr"
    output_file = "./data/dataset.tfrecord"

<<<<<<< HEAD
    # Years of interest
    years_of_interest = ["2021"]

    list_feature = [
        "fcci_ba",
        "gwis_ba",
        "mslp",
        "tp",
        "vpd",
        "sst",
        "t2m_mean",
        "ssr",
        "swvl1",
        "lst_day",
        "ndvi",
        "pop_dens",
    ]
=======
    list_feature = ['fcci_ba', 'gwis_ba', 'ndvi', 'pop_dens',]
>>>>>>> 38ab612b4db895ccd8bae2c91f41f80c969a6b3c

    # Execute main function
    main(input_file, output_file, list_feature, values=years_of_interest)
