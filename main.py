# Importing dependancies
# Pandas is used for data manipulation and analysis
# Matplotlib is used for visualization of the data
# Collections is a built-in module with
# Counter that is used to count items in iterables
# Math is a build-in module used for mathematical operations
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import math

# Load the dataset from a CSV file using pandas
dataset = pd.read_csv("datasets/diabetes_risk_dataset.csv")

# Define the columns to be used for the x, y, and z axes and label column
x_column = "sugar_intake_grams_per_day"
y_column = "bmi"
z_column = "blood_pressure"
label_column = "diabetes_risk_category"

# Limit the number of datapoints to be used for visualization
# This is done to speed up the process, as the dataset is very large
limit_datapoints = 1000

# Define a dict of colors to be used for each label type in the visualization
color_map = {
    "Low Risk": "green",
    "Prediabetes": "yellow", 
    "High Risk": "red"
}

# Create a new dataframe with only the relevant columns
datapoints = (
    dataset[[x_column, y_column, z_column, label_column]]
    .dropna() # Drop rows with missing values
    .head(limit_datapoints) # Limit the number of datapoints
)

# Create a 3D plot to visualize the latent space of the dataset
ax = plt.axes(projection='3d')

# Set the axis labels for the x, y, and z axes of the plot
ax.set_xlabel(x_column)
ax.set_ylabel(y_column)
ax.set_zlabel(z_column)

# Iterate through the groups and plot them
# Each group is plotted with a different color based on its label type

for label, group in datapoints.groupby(label_column):
    ax.scatter(
        group[x_column],
        group[y_column],
        group[z_column],
        color=color_map[label],
        label=label,
        s=10,
        alpha=0.2
    )

# Set the title of the plot and display the legend
ax.set_title("3D Scatter of Dataset")

# A legend is added to the plot to differentiate between the 
# different label types based on their colors
#ax.legend()

# Display the plot
#plt.show()

# Define a function to classify a new datapoint 
# based on the k-nearest neighbors algorithm
def classify(new_datapoint, k, labelled_data):

    # Create a list to store the distances between the new 
    # datapoint and each of the labelled datapoints
    label_distances = []

    # Iterate through the labelled data and calculate the distances
    # between the new datapoint and each labelled datapoint (p)
    # Iterrows also returns the index of the row
    # but we can ignore it with the _ variable
    for _, p in labelled_data.iterrows():
        # Calculating the distance using:
        # d = sqrt((x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2)
        a = [new_datapoint[x_column], new_datapoint[y_column], new_datapoint[z_column]]
        b = [p[x_column], p[y_column], p[z_column]]
        distance = math.dist(a, b)

        # Append the calculated distance and label
        label_distances.append((distance, p[label_column]))

    # Sort the label_distances list based on the calculated distances
    label_distances.sort()

    # Create a list to count the occurrences of each label type among the k nearest neighbors
    k_nearest_labels = [label for _, label in label_distances[:k]]

    # Return the most common label among the k nearest neighbors using Counter
    return Counter(k_nearest_labels).most_common(1)[0][0]

# Prepare a set of test datapoints to evaluate the accuracy of the Classify function
test_datapoints = (
    dataset[[x_column, y_column, z_column, label_column]]
    .dropna() 
    .tail(100) # Get the last 100 datapoints
)

# Create a new DataFrame to store the results of the classification of the test datapoints
results = pd.DataFrame(columns=[x_column, y_column, z_column, "Correct"])

# Iterate through the test datapoints and classify each one using the Classify function
for _, test_point in test_datapoints.iterrows():

    # Classify the new datapoint using the Classify function and the existing datapoints
    prediction = classify(test_point, k=5, labelled_data=datapoints)

    # Append the test point and its prediction result to the results DataFrame
    results = pd.concat([results, pd.DataFrame({
        x_column: test_point[x_column],
        y_column: test_point[y_column],
        z_column: test_point[z_column],
        "Correct": str(prediction == test_point[label_column])
    }, index=[0])], ignore_index=True)

# Calculate and print the accuracy of the predictions
accuracy = results["Correct"].value_counts()["True"] / len(test_datapoints)
print(f"Accuracy: {accuracy:.0%}")

# Add the test datapoints to the existing 3D plot, coloring them 
# based on whether the prediction was correct or not
ax.scatter(
    results[x_column],
    results[y_column],
    results[z_column],
    color=results["Correct"].map({"True": "green", "False": "red"}),
    label="Test Points",
    s=40,
    alpha=1
)

# Update the legend and display the plot with the new datapoints
ax.legend()
plt.show()