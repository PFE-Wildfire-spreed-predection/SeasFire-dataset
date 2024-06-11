import tensorflow as tf
import data as ld

# Load data
data = ld.load_dataset("../data/seasFire.tfrecord", batch_size=16)
# get the last ten samples in the dataset
for last_batch in data:
    pass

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


def serialize_example(features, output):
    """
    Creates a tf.Example message ready to be written to a file.
    """
    # Create a dictionary mapping the feature name to the tf.Example-compatible
    # data type.
    feature_dict = {}
    for i, feature in enumerate(INPUT_FEATURES):
        value = features[:, :, i].numpy()
        value = value.flatten()
        feature_dict[feature] = tf.train.Feature(
            float_list=tf.train.FloatList(value=value)
        )

    feature_dict["next_mask_0"] = tf.train.Feature(
        float_list=tf.train.FloatList(value=output)
    )

    # Create a Features message using tf.train.Example.
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature_dict))
    return example_proto.SerializeToString()


print(last_batch.shape)
# Specify the output path and create a TFRecordWriter
output_path = "../data/testset.tfrecord"
with tf.io.TFRecordWriter(output_path) as writer:
    for inputs, outputs in next(iter(last_batch)):
        # Serialize the example
        print(outputs.numpy().tolist()[0])
        example = serialize_example(inputs, outputs.numpy().tolist()[0])
        # Write the example to the file
        writer.write(example)
