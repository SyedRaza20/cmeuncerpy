# Buckle up because it is about to be historical CME predictions with an LOOCV technique

import polars as pl
from datetime import datetime
import sys

# to read times from files
def read_time_from_file(filename):
    with open(filename, 'r') as f:
        last_line = f.readlines()[-1]
    last_line = last_line.split()
    time = last_line[0]
    #make it datetime object
    time = datetime.strptime(time, '%Y/%m/%dT%H:%M')
    return time

address = "../../../Data/ImprovingCMEs2/"
ensemble_size = 21

schema = {}

# add the CME rows
schema["CME_num"] = pl.String
# add all the elongation angles
for i in range(21):
    schema[f"E_{i}"] = pl.Float64
# add the target (CME TOA not ensemble TOA)
schema["TOA"] = pl.Float64

# all the cmes - this makes the independent samples of the historical dataset
cmes = ['01_2010-04-03', '02_2010-05-23', '03_2010-08-01', '04_2011-09-06', 
        '05_2011-09-13', '06_2011-10-22', '07_2012-01-19', '08_2012-03-07', 
        '09_2012-06-14', '10_2012-07-03', '11_2012-07-12', '12_2012-09-27', 
        '13_2012-10-05']

# build the data frame
historical_data = pl.DataFrame(schema = schema)
print(historical_data)

# start to fill him up now
for cme in cmes:
    # make the first row of the dataframe
    row = []
    row.append(cme)

    # read the data from the train file
    data_A = pl.read_csv(address + 'training_data/Train_diff_' + cme + '_A_v2.txt')
    data_B = pl.read_csv(address + 'training_data/Train_diff_' + cme + '_B_v2.txt')

    # grab the locations to transit times
    erupt_file = address + "/erupt_and_arrival_times/" + cme + "/Erupt_time.txt"
    arrival_file = address + "/erupt_and_arrival_times/" + cme + "/Arrival_time.txt"

    # read the times
    erupt_time = read_time_from_file(erupt_file)
    arrival_time = read_time_from_file(arrival_file)

    # goes at the end
    transit_time = (arrival_time - erupt_time).total_seconds() / 3600.0
    row.append(transit_time)