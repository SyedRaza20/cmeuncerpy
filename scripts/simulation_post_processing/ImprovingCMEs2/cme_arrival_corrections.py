# These are the ML experiments that will be reported in the paper
# There are two modes to this:
#               (1) The first one finds the time common between the STEREO A 
#                   and STEREO B and gives a MAE estimate per minute. This 
#                   will tell us how the MAE is changing over time
#               (2) This mode will take only the last 90 minutes and provide the 
#                   mean and std

# THIS FILE REPRESENTS THE SECOND MODE. 

# the imports
import polars as pl
import polars.selectors as cs
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import linear_model
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from datetime import timedelta, datetime, date
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import sys
import os

# SETTINGS
################################################################################
pl.Config.set_tbl_cols(-1)      # polars settings to show all the columns
pl.Config.set_tbl_rows(-1)      # polars settings to show all the rows

which_craft = "AB"              # this can be A, B, or AB

address = "../../../Data/ImprovingCMEs2/"

minutes = 90                    # how many last minutes to use
################################################################################
# HELPER FUNCTIONS
################################################################################
# to read times from files
def read_time_from_file(filename):
    with open(filename, 'r') as f:
        last_line = f.readlines()[-1]
    last_line = last_line.split()
    time = last_line[0]
    #make it datetime object
    time = datetime.strptime(time, '%Y/%m/%dT%H:%M')
    return time

################################################################################
# the main code

# the out data frame
df_out = pl.DataFrame(schema = {"CME_num": pl.String, 
                        "Actual_TT": pl.Float64, 
                        "Seed_TT": pl.Float64, 
                        "Closest_TT_mean": pl.Float64,
                        "Closest_TT_std": pl.Float64,
                        "ML_TT_mean": pl.Float64, 
                        "ML_TT_std": pl.Float64,
                        "Seed_error": pl.Float64, 
                        "Closest_error_mean": pl.Float64,
                        "Closest_error_std": pl.Float64,
                        "ML_error_mean": pl.Float64,
                        "ML_error_std": pl.Float64})

cmes = ['13_2012-10-05', '01_2010-04-03', '02_2010-05-23', '03_2010-08-01', '04_2011-09-06', 
        '05_2011-09-13', '06_2011-10-22', '07_2012-01-19', '08_2012-03-07', 
        '09_2012-06-14', '10_2012-07-03', '11_2012-07-12', '12_2012-09-27', 
        '13_2012-10-05']

# making the file for storage
outfile = f"diff_results/ML_diff_results_{which_craft}.csv"
with open(outfile, 'w') as f:
    f.write('CME_num,Actual_TT,Seed_TT,Closest_TT_mean,Closest_TT_std,ML_TT_mean,ML_TT_std,Seed_error,Closest_error_mean,Closest_error_std,ML_error_mean,ML_error_std\n')

for cme in cmes:
    # the two things that need uncertainties 
    ML_uncertainty = {"ML_TT" : [], "ML_error": []}
    Closest_uncertainty = {"Closest_TT": [], "Closest_error": []}

    # get the cme eruption time
    erupt_file = address + "erupt_and_arrival_times/" + cme + "/Erupt_time.txt"
    erupt_time = read_time_from_file(erupt_file)

    # get the cme arrival time 
    arrival_file = address + "erupt_and_arrival_times/" + cme + "/Arrival_time.txt"
    arrival_time = read_time_from_file(arrival_file)

    # what is the cme travel time in hours
    cme_obs_travel_time = (arrival_time - erupt_time).total_seconds() / 3600

    # read the data from the train file
    data_A = pl.read_csv(address + 'training_data/Train_diff_' + cme + '_A_v2.txt')
    data_B = pl.read_csv(address + 'training_data/Train_diff_' + cme + '_B_v2.txt')

    # convert string to datetime object
    data_A = data_A.with_columns(
        pl.col("Time").str.to_datetime(format = "%Y-%m-%d %H:%M:%S")
    )

    data_B = data_B.with_columns(
        pl.col("Time").str.to_datetime(format = "%Y-%m-%d %H:%M:%S")
    )

    # also grab the seed travel time here. look for the travel_time columnm of ensemble member 11
    seed_travel_time = data_A.filter(pl.col("ensemble_member") == 11).select(pl.col("Travel_time")).item(0, 0)

    # Combine the two data frames
    data_intersection = data_A.join(data_B, on = ["Time", "ensemble_member"], how = "inner")
    data_intersection = data_intersection.select(["Time", "ensemble_member", "EA_diff_A", "EA_diff_B", "Travel_time"])
    data_intersection = data_intersection.sort("Time")

    # keep only the last 90 minutes of data_intersection
    data_intersection = data_intersection.filter(
        pl.col("Time") >= pl.col("Time").max() - pl.duration(minutes=minutes)
    )

    unique_times = (data_intersection
                        .select(pl.col("Time").unique())
                        .sort("Time")
                        .to_series()
                        .to_list()
                    )

    for i in range(90, minutes + 1):
        # the feature matrix
        X = data_intersection.filter(pl.col("Time") == unique_times[i])
        # now do the ML here
        if which_craft == "AB":
            X = X.select(["EA_diff_A", "EA_diff_B"])

            # benchmarking against the lowest value - getting the index and magnitude here
            res = X.select(
                (pl.col("EA_diff_A").pow(2) + pl.col("EA_diff_B").pow(2)).sqrt().alias("mag")
            ).with_row_index("idx").sort("mag").row(0)
            
            min_idx, min_mag = res

        elif which_craft == "A":
            X = X.select("EA_diff_A")

            res = X.select(
                (pl.col("EA_diff_A").pow(2)).sqrt().alias("mag")
            ).with_row_index("idx").sort("mag").row(0)

            min_idx, min_mag = res

        elif which_craft == "B":
            X = X.select("EA_diff_B")

            res = X.select(
                (pl.col("EA_diff_B").pow(2)).sqrt().alias("mag")
            ).with_row_index("idx").sort("mag").row(0)
            
            min_idx, min_mag = res

        y = data_intersection.filter(pl.col("Time") == unique_times[i])
        y = y.select("Travel_time")
        y = y.to_numpy().ravel()

        print("The feature matrix: ", X)
        print("\n")
        print("The target vector", y)
        sys.exit()

        # make the ML model (try linear models)
        model = linear_model.LassoLarsCV(cv = 2)                        
        # model = linear_model.RANSACRegressor()
        # model = linear_model.TheilSenRegressor()
        
        # train the model
        model.fit(X, y)

        # now to inference - pass them in as ['EA_diff_A', 'EA_diff_B']
        if which_craft == "AB":
            X_inference = pl.DataFrame([[0.0], [0.0]],
                schema = ['EA_diff_A', 'EA_diff_B'])
            
        elif which_craft == "A":
            X_inference = pl.DataFrame([[0.0]],
                schema = ["EA_diff_A"])
            
        elif which_craft == "B":
            X_inference = pl.DataFrame([[0.0]],
                schema = ["EA_diff_B"])

        prediction = model.predict(X_inference)[0] # to have it as a float because model.predict() returns an array

        # calculate the errors for analysis later
        seed_error = cme_obs_travel_time - seed_travel_time
        closest_error = cme_obs_travel_time - y[min_idx]
        ML_error = cme_obs_travel_time - prediction
        ML_uncertainty["ML_TT"].append(prediction)
        ML_uncertainty["ML_error"].append(ML_error)
        Closest_uncertainty["Closest_TT"].append(y[min_idx])
        Closest_uncertainty["Closest_error"].append(closest_error)

    # make the new row and concatenate with df_out
    new_inference = pl.DataFrame([{"CME_num": cme, "Actual_TT": cme_obs_travel_time, "Seed_TT": seed_travel_time, "Closest_TT_mean": np.mean(Closest_uncertainty["Closest_TT"]), "Closest_TT_std": np.std(Closest_uncertainty["Closest_TT"]), "ML_TT_mean": np.mean(ML_uncertainty["ML_TT"]), "ML_TT_std": np.std(ML_uncertainty["ML_TT"]), "Seed_error": seed_error, "Closest_error_mean": np.mean(Closest_uncertainty["Closest_error"]), "Closest_error_std": np.std(Closest_uncertainty["Closest_error"]), "ML_error_mean": np.mean(ML_uncertainty["ML_error"]), "ML_error_std": np.std(ML_uncertainty["ML_error"])}])

    df_out = pl.concat([df_out, new_inference])

# write the data frame in a csv file.
df_out.with_columns(
    cs.numeric().map_elements(
        lambda x: f"{x:.5g}" if x is not None else None, 
        return_dtype=pl.String
    )
).write_csv(outfile)

# after this is done, you can derive statistics (me, mae, and std) from the written file :)
results = pl.read_csv(outfile)
print("ML MAE = ", results["ML_error_mean"].abs().mean())
print("ML ME = ", results["ML_error_mean"].mean())
print("ML STD = ", results["ML_error_mean"].std())
print("\n")
print("Seed MAE = ", results["Seed_error"].abs().mean())
print("Seed ME = ", results["Seed_error"].mean())
print("Seed STD = ", results["Seed_error"].std())
print("\n")
print("Closest MAE = ", results["Closest_error_mean"].abs().mean())
print("Closest ME = ", results["Closest_error_mean"].mean())
print("Closest STD = ", results["Closest_error_mean"].std())