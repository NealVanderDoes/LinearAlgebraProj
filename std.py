import pandas as pd

bass = pd.read_csv("bass_kicks.csv")
print(bass.groupby("field_goal_result")["kick_distance"].agg(["count", "mean", "std"]))
print("all kicks:", bass.kick_distance.agg(["count", "mean", "std"]).round(1).to_dict())