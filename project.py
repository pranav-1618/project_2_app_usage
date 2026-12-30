import pandas as pd
import numpy as np

df=pd.read_csv("day02_usage.csv")
chat=df["Chat"].to_numpy()
video=df["Video"].to_numpy()
study=df["Study"].to_numpy()
games=df["Games"].to_numpy()
# print(df["Chat"].count())
# print(f"chat:{df['Chat'].sum()}")
# print(f"chat_avg:{df['Chat'].mean().round(1)}")
# print(f"video:{df['Video'].sum()}")
# print(f"video_avg:{df['Video'].mean().round(1)}")
# print(f"study:{df['Study'].sum()}")
# print(f"study_avg:{df['Study'].mean().round(1)}")
# print(f"games:{df['Games'].sum()}")
# print(f"games_avg:{df['Games'].mean().round(1)}")


# df["Study minus games"]=df['Study']-df['Games']
# study_minus_games=df["Study minus games"].to_numpy()
# print(f"best value:{int(study_minus_games.argmax())+1}")
# print(f"worst value:{int(study_minus_games.argmin())+1}")

# names=["Chat","Video","Study","Games"]
# winners=[]
# for i in range(len(chat)):
#     day_values=[chat[i],video[i],study[i],games[i]]
#     best=0
#     for j in range(1,4):
#         if day_values[j]>day_values[best]:
#             best=j
#     winners.append(names[best])


# total=chat+video+study+games
# divchat=(chat/total)*100
# divvideo=(video/total)*100
# divstudy=(study/total)*100
# divgames=(games/total)*100
# print(divchat,divvideo,divstudy,divgames)

data = df[["Chat", "Video", "Study", "Games"]].to_numpy()
print("Shape:", data.shape)


app_totals = data.sum(axis=0)
day_totals = data.sum(axis=1)

app_means = data.mean(axis=0)
day_means = data.mean(axis=1)

print("App Totals (matches Step 2):", app_totals)

names = np.array(["Chat", "Video", "Study", "Games"])

winners = names[data.argmax(axis=1)]
print("Winners:", winners)

unique_winners, counts = np.unique(winners, return_counts=True)
print("Win Counts:", dict(zip(unique_winners, counts)))


percentages = (data / day_totals[:, np.newaxis]) * 100
print("First row percentage sum (must be 100):", percentages[0].sum())
 

peak_scaled = data / data.max(axis=0)

busiest_day_idx = data.sum(axis=1).argmax()
busiest_day_minutes = data.sum(axis=1).max()
print(f"Busiest day: Day {busiest_day_idx + 1} with {busiest_day_minutes} total minutes")
