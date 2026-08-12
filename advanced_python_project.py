import pandas as pd
import numpy as np
import re

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt

df = pd.read_csv('mati.csv')

# create new columns for dataset access

df.columns = [
    "tweet_id",
    "timestamp",
    "column_3",
    "author_id",
    "language",
    "column_6",
    "column_7",
    "column_8",
    "column_9",
    "missing_values",
    "text"
]

# list columns
df.columns.tolist()

# print first row
print(df.iloc[0])

# filtering irrelevant tweets

df["text"] = df["text"].fillna("").astype(str)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"@\w+", "", text)             # remove mentions
    text = re.sub(r"\s+", " ", text).strip()     # normalize whitespace
    return text

df["clean_text"] = df["text"].apply(clean_text)

# filter keywords
mati_keywords = [
    "μάτι",
    "mati",
    "πυρκαγιά",
    "πυρκαγιές",
    "φωτιά",
    "φωτιές",
    "φωτιάς",
    "ραφήνα",
    "ραφήνας",
    "νέος βουτζάς",
    "κόκκινο λιμανάκι",
    "εκκένωση",
    "εκκενώθηκε",
    "πυροσβεστική",
    "πυροσβέστης",
    "πυροσβέστες",
    "διασώστες",
    "νεκροί",
    "νεκρών",
    "τραυματίες",
    "εγκλωβισμένοι",
    "εγκλωβισμένοι",
    "πυρόπληκτοι",
    "πυρόπληκτων"
]

# create pattern for regex search
pattern = "|".join(re.escape(keyword) for keyword in mati_keywords)

df["is_relevant"] = df["clean_text"].str.contains(
    pattern,
    case=False,
    regex=True
)

# check if tweet is relevant
print(df["is_relevant"].value_counts())

# percentage of relevant tweets
print(df["is_relevant"].value_counts(normalize=True) * 100)

# inspect relevant tweets on 20 tweets

df[df["is_relevant"]].sample(
    min(20, df["is_relevant"].sum()),
    random_state=42
)[["text"]]

# inspect irrelevant tweets on 20 tweets

df[~df["is_relevant"]].sample(
    min(20, (~df["is_relevant"]).sum()),
    random_state=42
)[["text"]]

# calculate metrics on a sample of 200 tweets
sample = df.sample(200, random_state=42).copy()

# true positive candidates
tp_candidates = sample[sample["is_relevant"] == True]
print(tp_candidates[["tweet_id", "text"]].to_string(index=False))

# false positive candidates

fp_candidates = sample[
    (sample["is_relevant"] == True) &
    (~sample["clean_text"].str.contains("μάτι|ραφήνα|πυρκαγιά", regex=True))
]

print(fp_candidates[["tweet_id", "text"]].to_string(index=False))

# false negative candidates

fn_candidates = sample[sample["is_relevant"] == False]
print(fn_candidates[["tweet_id", "text"]].to_string(index=False))

# true negative candidates

tn_candidates = sample[sample["is_relevant"] == False]
print(tn_candidates[["tweet_id", "text"]].to_string(index=False))

sample = df.sample(200, random_state=42).copy()

relevant_sample = sample[sample["is_relevant"]]
irrelevant_sample = sample[~sample["is_relevant"]]

print("Relevant tweets in sample:", len(relevant_sample))
print("Irrelevant tweets in sample:", len(irrelevant_sample))

# inspect both samples
print(relevant_sample[["tweet_id", "text"]].to_string(index=False))
print(irrelevant_sample[["tweet_id", "text"]].to_string(index=False))

# calculate frequency of each keyword
keyword_counts = {}

for keyword in mati_keywords:
    keyword_counts[keyword] = df["clean_text"].str.contains(
        re.escape(keyword),
        case=False,
        regex=True
    ).sum()

keyword_counts = pd.Series(
    keyword_counts
).sort_values(ascending=False)

print("\n--- Keyword frequencies ---")
print(keyword_counts)

# convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# remove rows with invalid timestamps
df = df.dropna(subset=["timestamp"])

# calculate daily tweet volume
daily_volume = (
    df.set_index("timestamp")
      .resample("D")
      .size()
)


print("Daily tweet volume:")
print(daily_volume)

# calculate 7-day rolling mean
rolling_mean = daily_volume.rolling(
    window=7,
    min_periods=1
).mean()

# calculate 7-day rolling standard deviation
rolling_std = daily_volume.rolling(
    window=7,
    min_periods=1
).std()

# define burst threshold
threshold = rolling_mean + (2 * rolling_std)

# identify burst days
burst_days = daily_volume > threshold

print("Burst days:")
print(daily_volume[burst_days])

# count burst days
print("Number of burst days:", burst_days.sum())

# visualize daily volume and rolling mean
plt.figure(figsize=(14, 6))

plt.plot(
    daily_volume.index,
    daily_volume.values,
    label="Daily tweet volume"
)

plt.plot(
    rolling_mean.index,
    rolling_mean.values,
    label="7-day rolling mean"
)

plt.plot(
    threshold.index,
    threshold.values,
    linestyle="--",
    label="Burst threshold"
)


# Highlight burst days
plt.scatter(
    daily_volume.index[burst_days],
    daily_volume[burst_days],
    label="Burst days",
    zorder=5
)


plt.xlabel("Date")
plt.ylabel("Number of tweets")
plt.title("Daily Tweet Volume and Detected Burst Periods")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# prepare timestamps
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

df = df.dropna(
    subset=["timestamp", "author_id"]
)

# sort tweets by author and timestamp
df = df.sort_values(
    ["author_id", "timestamp"]
)

# total tweets per author
tweet_counts = (
    df.groupby("author_id")
      .size()
      .rename("total_tweets")
)

# first and last tweet of each author
first_tweet = (
    df.groupby("author_id")["timestamp"]
      .min()
      .rename("first_tweet")
)

last_tweet = (
    df.groupby("author_id")["timestamp"]
      .max()
      .rename("last_tweet")
)

# calculate activity span
activity_span = (
    last_tweet - first_tweet
).dt.total_seconds() / 3600

activity_span = activity_span.rename(
    "activity_span_hours"
)

# calculate time between consecutive tweets
df["time_difference"] = (
    df.groupby("author_id")["timestamp"]
      .diff()
)

# convert time difference to hours
df["time_difference_hours"] = (
    df["time_difference"]
    .dt.total_seconds() / 3600
)

# average interval per author

average_interval = (
    df.groupby("author_id")["time_difference_hours"]
      .mean()
      .rename("average_interval_hours")
)

# combine all metrics
author_stats = pd.concat(
    [
        tweet_counts,
        first_tweet,
        last_tweet,
        activity_span,
        average_interval
    ],
    axis=1
)

print("\nAuthor statistics:")
print(author_stats.head())

# handle authors with only one tweet (NaN average interval)
author_stats["average_interval_hours"] = (
    author_stats["average_interval_hours"]
    .fillna(0)
)

# normalize the metrics

# Normalize total tweets
max_tweets = author_stats["total_tweets"].max()

if max_tweets > 0:
    author_stats["tweets_norm"] = (
        author_stats["total_tweets"] /
        max_tweets
    )
else:
    author_stats["tweets_norm"] = 0


# Normalize activity span
max_span = author_stats["activity_span_hours"].max()

if max_span > 0:
    author_stats["span_norm"] = (
        author_stats["activity_span_hours"] /
        max_span
    )
else:
    author_stats["span_norm"] = 0

# Calculate inverse time interval
author_stats["interval_score"] = np.where(
    author_stats["average_interval_hours"] > 0,
    1 / author_stats["average_interval_hours"],
    0
)


# Normalize interval score
max_interval_score = (
    author_stats["interval_score"].max()
)

if max_interval_score > 0:
    author_stats["interval_norm"] = (
        author_stats["interval_score"] /
        max_interval_score
    )
else:
    author_stats["interval_norm"] = 0

# Weighted activity score

author_stats["activity_score"] = (
    0.50 * author_stats["tweets_norm"] +
    0.30 * author_stats["span_norm"] +
    0.20 * author_stats["interval_norm"]
)

# Rank authors
author_stats = author_stats.sort_values(
    "activity_score",
    ascending=False
)

author_stats["rank"] = range(
    1,
    len(author_stats) + 1
)


print("\nTop authors:")
print(
    author_stats[
        [
            "total_tweets",
            "activity_span_hours",
            "average_interval_hours",
            "activity_score",
            "rank"
        ]
    ].head(10)
)

# verify metrics for visualization

print("tweet_counts:", len(tweet_counts))
print("first_tweet:", len(first_tweet))
print("last_tweet:", len(last_tweet))
print("activity_span:", len(activity_span))
print("average_interval:", len(average_interval))

# visualize top 10 authors by tweet count (1)
top10_tweets = (
    author_stats
    .sort_values(
        "total_tweets",
        ascending=False
    )
    .head(10)
)

plt.figure(figsize=(12, 6))

plt.bar(
    top10_tweets.index.astype(str),
    top10_tweets["total_tweets"]
)

plt.xlabel("Author ID")
plt.ylabel("Number of Tweets")
plt.title("Top 10 Authors by Number of Tweets")

# visualize top 10 authors by activity score (2)

top10_score = author_stats.head(10)

plt.figure(figsize=(12, 6))

plt.bar(
    top10_score.index.astype(str),
    top10_score["activity_score"]
)

plt.xlabel("Author ID")
plt.ylabel("Activity Score")
plt.title("Top 10 Authors by Activity Score")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# make sure timestamp is in datetime format

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

# remove rows with invalid timestamps
df = df.dropna(subset=["timestamp"])

# extract the hour from the timestamp
df["hour"] = df["timestamp"].dt.hour

# count tweets per hour
hourly_volume = (
    df.groupby("hour")
      .size()
)


# Make sure all 24 hours are included
hourly_volume = hourly_volume.reindex(
    range(24),
    fill_value=0
)


print("Tweet volume by hour:")
print(hourly_volume)

# calculate average tweet volume by hour across days
daily_hourly_volume = (
    df.groupby([
        df["timestamp"].dt.date,
        "hour"
    ])
    .size()
    .unstack(fill_value=0)
)

# ensure all 24 hours exist
daily_hourly_volume = daily_hourly_volume.reindex(
    columns=range(24),
    fill_value=0
)

average_hourly_volume = (
    daily_hourly_volume.mean()
)

print("\nAverage tweet volume by hour:")
print(average_hourly_volume)

# identify high and low activity hours

mean_volume = average_hourly_volume.mean()
std_volume = average_hourly_volume.std()

high_activity = average_hourly_volume[
    average_hourly_volume > mean_volume + std_volume
]

low_activity = average_hourly_volume[
    average_hourly_volume < mean_volume - std_volume
]

print("\nHigh-activity hours:")
print(high_activity)

print("\nLow-activity hours:")
print(low_activity)

# find busiest and quietest hours

busiest_hour = average_hourly_volume.idxmax()
busiest_volume = average_hourly_volume.max()

quietest_hour = average_hourly_volume.idxmin()
quietest_volume = average_hourly_volume.min()


print(
    "\nBusiest hour:",
    f"{busiest_hour:02d}:00",
    "with an average of",
    round(busiest_volume, 2),
    "tweets"
)


print(
    "Quietest hour:",
    f"{quietest_hour:02d}:00",
    "with an average of",
    round(quietest_volume, 2),
    "tweets"
)

# create bar plot

plt.figure(figsize=(12, 6))

plt.bar(
    average_hourly_volume.index,
    average_hourly_volume.values
)

plt.xlabel("Hour of Day")
plt.ylabel("Average Tweet Volume")
plt.title("Average Tweet Activity by Hour of Day")

plt.xticks(range(24))

plt.tight_layout()
plt.show()

# convert engagement columns to numeric

df["column_6"] = pd.to_numeric(
    df["column_6"],
    errors="coerce"
).fillna(0)

df["column_7"] = pd.to_numeric(
    df["column_7"],
    errors="coerce"
).fillna(0)

df["column_8"] = pd.to_numeric(
    df["column_8"],
    errors="coerce"
).fillna(0)

# calculate total engagement for each tweet

df["total_engagement"] = (
    df["column_6"] +
    df["column_7"] +
    df["column_8"]
)

# group by author

author_engagement = (
    df.groupby("author_id")
      .agg(
          total_tweets=("tweet_id", "count"),
          total_likes=("column_6", "sum"),
          total_retweets=("column_7", "sum"),
          total_replies=("column_8", "sum"),
          total_engagement=("total_engagement", "sum")
      )
)

# calculate engagement rate per tweet

author_engagement["engagement_rate"] = (
    author_engagement["total_engagement"] /
    author_engagement["total_tweets"]
)

# rank authors by engagement rate

author_engagement = author_engagement.sort_values(
    "engagement_rate",
    ascending=False
)


print("\nTop authors by engagement rate:")

print(
    author_engagement.head(20)
)

# visualize top 10 authors by engagement rate

top10 = author_engagement.head(10)


plt.figure(figsize=(12, 6))

plt.bar(
    top10.index.astype(str),
    top10["engagement_rate"]
)

plt.xlabel("Author ID")
plt.ylabel("Average Engagement per Tweet")
plt.title("Top 10 Authors by Engagement Rate")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# prepare data
# make sure timestamps are in datetime format

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce",
    utc=True
)

# remove rows without an author or timestamp
df = df.dropna(
    subset=["author_id", "timestamp"]
).copy()

# sort by author and timestamp
df = df.sort_values(
    ["author_id", "timestamp"]
)

# check author activity
author_tweet_counts = (
    df.groupby("author_id")
    .size()
)

# print total tweets
print("Total tweets:", len(df))

# print unique authors
print(
    "Unique authors:",
    df["author_id"].nunique()
)

# print authors with multiple tweets
print(
    "Authors with multiple tweets:",
    (author_tweet_counts > 1).sum()
)

# calculate time gaps
df["time_gap"] = (
    df.groupby("author_id")["timestamp"]
    .diff()
)

# convert time gaps to minutes
df["time_gap_minutes"] = (
    df["time_gap"]
    .dt.total_seconds() / 60
)

# check whether valid gaps exist
valid_gaps = df["time_gap_minutes"].notna().sum()

print(
    "Valid author-level time gaps:",
    valid_gaps
)

# perform analysis only if gaps exist
if valid_gaps > 0:

    # average time gap
    average_gap = (
        df.groupby("author_id")["time_gap_minutes"]
        .mean()
        .rename("average_gap_minutes")
    )

    # standard deviation of time gaps
    std_gap = (
        df.groupby("author_id")["time_gap_minutes"]
        .std()
        .rename("std_gap_minutes")
    )

    # short gaps (< 1 minute)
    short_gap_count = (
        df[df["time_gap_minutes"] < 1]
        .groupby("author_id")
        .size()
        .rename("short_gap_count")
    )

    # long gaps (> 1 day)
    long_gap_count = (
        df[df["time_gap_minutes"] > 24 * 60]
        .groupby("author_id")
        .size()
        .rename("long_gap_count")
    )

    # combine statistics
    time_gap_stats = pd.concat(
        [
            average_gap,
            std_gap,
            short_gap_count,
            long_gap_count
        ],
        axis=1
    )

    # replace missing counts with zero

    time_gap_stats[
        ["short_gap_count", "long_gap_count"]
    ] = time_gap_stats[
        ["short_gap_count", "long_gap_count"]
    ].fillna(0)

    # calculate irregularity score

    time_gap_stats["irregularity_score"] = (
        time_gap_stats["short_gap_count"] +
        time_gap_stats["long_gap_count"]
    )

    # sort authors by irregularity
    time_gap_stats = time_gap_stats.sort_values(
        "irregularity_score",
        ascending=False
    )

    # display results
    print("\nTime-gap statistics by author:")

    print(
        time_gap_stats
        .reset_index()
        .head(20)
    )

else:

    print(
        "\nNo author-level time gaps can be calculated."
    )

    print(
        "Each author appears only once in the dataset."
    )

# dataset characteristics visualization

total_tweets = len(df)
unique_authors = df["author_id"].nunique()
multiple_tweet_authors = (
    df["author_id"].value_counts() > 1
).sum()

labels = [
    "Total Tweets",
    "Unique Authors",
    "Authors with Multiple Tweets"
]

values = [
    total_tweets,
    unique_authors,
    multiple_tweet_authors
]

plt.figure(figsize=(10, 6))

plt.bar(labels, values)

plt.ylabel("Count")
plt.title("Author and Tweet Distribution")

plt.xticks(rotation=20)

plt.tight_layout()
plt.show()

# make sure timestamp is datetime
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

df = df.dropna(subset=["timestamp"])

# extract year, week, and day of week
iso_calendar = df["timestamp"].dt.isocalendar()

df["year"] = iso_calendar.year
df["week"] = iso_calendar.week

# Monday = 0, Sunday = 6
df["day_of_week"] = df["timestamp"].dt.dayofweek

# create day names

day_names = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
}

df["day_name"] = df["day_of_week"].map(day_names)


# create year-week identifier
df["year_week"] = (
    df["year"].astype(str)
    + "-W"
    + df["week"].astype(str).str.zfill(2)
)

# calculate total tweet volume for each week

weekly_volume = (
    df.groupby(["year", "week"])
      .size()
      .reset_index(name="tweet_volume")
)

weekly_volume["year_week"] = (
    weekly_volume["year"].astype(str)
    + "-W"
    + weekly_volume["week"].astype(str).str.zfill(2)
)


print("\nWeekly tweet volume:")
print(weekly_volume)

# create data for the heatmap

heatmap_data = (
    df.groupby(["year_week", "day_of_week"])
      .size()
      .unstack(fill_value=0)
)


# Make sure all seven days are present
heatmap_data = heatmap_data.reindex(
    columns=range(7),
    fill_value=0
)


# Rename columns
heatmap_data.columns = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]


print("\nHeatmap data:")
print(heatmap_data)

# create heatmap

plt.figure(figsize=(12, 10))

plt.imshow(
    heatmap_data,
    aspect="auto",
    interpolation="nearest"
)

plt.colorbar(
    label="Number of Tweets"
)

plt.xlabel("Day of Week")
plt.ylabel("Week")
plt.title("Weekly Tweet Activity by Day of Week")

plt.xticks(
    range(7),
    heatmap_data.columns,
    rotation=45
)

plt.yticks(
    range(len(heatmap_data)),
    heatmap_data.index
)

plt.tight_layout()
plt.show()

# find the most active weeks
weekly_volume_sorted = weekly_volume.sort_values(
    "tweet_volume",
    ascending=False
)

print("\nTop 10 most active weeks:")

print(
    weekly_volume_sorted.head(10)
)

# find the least active weeks
print("\nTop 10 least active weeks:")

print(
    weekly_volume
    .sort_values("tweet_volume")
    .head(10)
)

# find the busiest days in the heatmap
daily_activity = (
    df.groupby("day_name")
      .size()
      .sort_values(ascending=False)
)

print("\nTweet volume by day of week:")
print(daily_activity)

# prepare the tweet text
df["text"] = (df["text"].fillna("").astype(str))


# identify retweets
df["is_retweet"] = df["text"].str.contains(r"^\s*RT\s+@\w+", case=False, regex=True)

# create original-tweet indicator
df["is_original"] = ~df["is_retweet"]


# check retweet classification
print("\nRetweet classification:")
print(df["is_retweet"].value_counts())

# check for missing values

print("\nMissing values:")
print(
    df[
        ["is_retweet", "is_original"]
    ].isna().sum()
)

# count retweets and original tweets per author

author_retweets = (
    df.groupby("author_id")
    .agg(
        total_tweets=("tweet_id", "count"),
        retweets=("is_retweet", "sum"),
        original_tweets=("is_original", "sum")
    )
)


# calculate retweet percentage

author_retweets["retweet_percentage"] = (
    author_retweets["retweets"] /
    author_retweets["total_tweets"]
) * 100

# calculate retweet-to-original ratio

author_retweets["retweet_original_ratio"] = np.where(
    author_retweets["original_tweets"] > 0,
    author_retweets["retweets"] /
    author_retweets["original_tweets"],
    np.nan
)

# rank authors by retweet dependency
author_retweets = (author_retweets.sort_values("retweet_percentage", ascending=False))

# display results
print("\nAuthors ranked by retweet dependency:")
print(author_retweets.head(20))


# check NaN values
print("\nNaN values:")
print(author_retweets.isna().sum())

# visualize retweet dependency
plt.figure(figsize=(10, 6))

plt.hist(
    author_retweets["retweet_percentage"],
    bins=20
)

plt.xlabel("Percentage of Tweets that are Retweets")
plt.ylabel("Number of Authors")
plt.title("Distribution of Retweet Dependency Across Authors")

plt.tight_layout()
plt.show()

# identify authors who mostly create original content
top_original = (
    author_retweets
    .sort_values(
        "retweet_percentage",
        ascending=True
    )
    .head(10)
)

print("\nAuthors with the lowest retweet dependency:")

print(top_original)

# verify number of retweets and original tweets

print("Total tweets:", len(df))
print("Retweets:", df["is_retweet"].sum())
print("Original tweets:", df["is_original"].sum())

# make sure timestamp is datetime
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce",
    utc=True
)

# remove rows without timestamp or author
df = df.dropna(
    subset=["timestamp", "author_id"]
).copy()

# get burst dates
burst_dates = daily_volume.index[burst_days]

burst_dates = pd.DatetimeIndex(burst_dates)

print("Burst dates:")
print(burst_dates)

# group consecutive burst days into burst periods

burst_periods = []

if len(burst_dates) > 0:

    start = burst_dates[0]
    previous = burst_dates[0]

    for current in burst_dates[1:]:

        if (current - previous).days == 1:

            previous = current

        else:

            burst_periods.append(
                (start, previous)
            )

            start = current
            previous = current

    # Add final burst

    burst_periods.append(
        (start, previous)
    )


print("\nBurst periods:")

for i, (start, end) in enumerate(
    burst_periods,
    start=1
):

    print(
        f"Burst {i}: "
        f"{start.date()} -> {end.date()}"
    )

# analyze each burst
burst_results = []


for burst_number, (burst_start, burst_end_date) in enumerate(burst_periods,start=1):

    # end of burst is the beginning of the following day
    burst_end = (
        burst_end_date +
        pd.Timedelta(days=1)
    )


    # six-hour window before burst
    window_start = (
        burst_start -
        pd.Timedelta(hours=6)
    )


    # tweets before burst
    window_tweets = df[
        (df["timestamp"] >= window_start) &
        (df["timestamp"] < burst_start)
    ]


    # tweets during burst
    burst_tweets = df[
        (df["timestamp"] >= burst_start) &
        (df["timestamp"] < burst_end)
    ]


    # skip empty bursts
    if burst_tweets.empty:
        continue


    # authors active during burst
    burst_authors = (burst_tweets.groupby("author_id").size().rename("burst_tweets").reset_index())


    # authors active before burst
    window_authors = (window_tweets.groupby("author_id")
        .agg(
            window_tweets=("tweet_id", "count"),
            first_window_tweet=("timestamp", "min")
        )
        .reset_index()
    )


    # keep only authors active both before and during the burst
    author_analysis = burst_authors.merge(window_authors, on="author_id", how="inner")


    # if no author was active both before and during the burst, skip it
    if author_analysis.empty:
        continue


    # total tweets during burst
    total_burst_tweets = len(burst_tweets)

    # burst contribution percentage
    author_analysis[
        "burst_contribution_pct"
    ] = (
        author_analysis["burst_tweets"] /
        total_burst_tweets
    ) * 100


    # calculate lag time

    author_analysis["lag_minutes"] = (
        burst_start -
        author_analysis["first_window_tweet"]
    ).dt.total_seconds() / 60


    # add burst information
    author_analysis["burst_number"] = burst_number

    author_analysis["burst_start"] = burst_start

    author_analysis["burst_end"] = burst_end

    author_analysis["total_burst_tweets"] = total_burst_tweets


    # keep useful columns
    author_analysis = author_analysis[
        [
            "burst_number",
            "burst_start",
            "burst_end",
            "author_id",
            "burst_tweets",
            "total_burst_tweets",
            "burst_contribution_pct",
            "window_tweets",
            "first_window_tweet",
            "lag_minutes"
        ]
    ]


    # store results
    burst_results.append(
        author_analysis
    )

# combine all burst results

if burst_results:
    burst_analysis = pd.concat(burst_results, ignore_index=True)
else:
    burst_analysis = pd.DataFrame(
        columns=[
            "burst_number",
            "burst_start",
            "burst_end",
            "author_id",
            "burst_tweets",
            "total_burst_tweets",
            "burst_contribution_pct",
            "window_tweets",
            "first_window_tweet",
            "lag_minutes"
        ]
    )

# check for missing values in burst analysis
print("\nMissing values:")
print(burst_analysis.isna().sum())

# display burst analysis results

print("\nBurst-origin analysis:")
print(burst_analysis.head(20))

# author contribution to each burst
burst_contribution_results = []

for burst_number, (burst_start, burst_end_date) in enumerate(
    burst_periods,
    start=1
):

    # End of burst
    burst_end = (
        burst_end_date +
        pd.Timedelta(days=1)
    )

    # Tweets during the burst
    burst_tweets = df[
        (df["timestamp"] >= burst_start) &
        (df["timestamp"] < burst_end)
    ]

    # Skip empty bursts
    if burst_tweets.empty:
        continue

    # Total tweets in burst
    total_burst_tweets = len(burst_tweets)

    # Tweets per author
    author_counts = (
        burst_tweets
        .groupby("author_id")
        .size()
        .reset_index(name="burst_tweets")
    )

    # Contribution percentage
    author_counts["burst_contribution_pct"] = (
        author_counts["burst_tweets"] /
        total_burst_tweets
    ) * 100

    # Add burst information
    author_counts["burst_number"] = burst_number
    author_counts["burst_start"] = burst_start
    author_counts["burst_end"] = burst_end
    author_counts["total_burst_tweets"] = total_burst_tweets

    # Store results
    burst_contribution_results.append(
        author_counts
    )


# combine results
if burst_contribution_results:

    burst_contribution = pd.concat(
        burst_contribution_results,
        ignore_index=True
    )

else:

    burst_contribution = pd.DataFrame()

# rank authors
if not burst_contribution.empty:

    burst_contribution = (
        burst_contribution
        .sort_values(
            "burst_contribution_pct",
            ascending=False
        )
        .reset_index(drop=True)
    )

    burst_contribution["rank"] = (
        burst_contribution.index + 1
    )

# display results
print("\nRanked authors by burst contribution:")

print(
    burst_contribution[
        [
            "rank",
            "burst_number",
            "author_id",
            "burst_tweets",
            "total_burst_tweets",
            "burst_contribution_pct"
        ]
    ].head(20)
)

print("Number of rows:", len(burst_contribution))

# visualize top burst contributors

top10_burst_authors = (
    burst_contribution
    .sort_values(
        "burst_contribution_pct",
        ascending=False
    )
    .head(10)
)

plt.figure(figsize=(12, 6))

plt.bar(
    top10_burst_authors["author_id"].astype(str),
    top10_burst_authors["burst_contribution_pct"]
)

plt.xlabel("Author ID")
plt.ylabel("Burst Contribution (%)")
plt.title("Top 10 Authors by Burst Contribution")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# top authors by number of burst tweets
top10_burst_tweets = (
    burst_contribution
    .sort_values(
        "burst_tweets",
        ascending=False
    )
    .head(10)
)

plt.figure(figsize=(12, 6))

plt.bar(
    top10_burst_tweets["author_id"].astype(str),
    top10_burst_tweets["burst_tweets"]
)

plt.xlabel("Author ID")
plt.ylabel("Tweets During Burst")
plt.title("Top Authors by Number of Tweets During Bursts")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# authors contributing to multiple bursts
if not burst_contribution.empty:

    author_burst_summary = (
        burst_contribution
        .groupby("author_id")
        .agg(
            number_of_bursts=(
                "burst_number",
                "nunique"
            ),
            average_burst_contribution=(
                "burst_contribution_pct",
                "mean"
            ),
            total_burst_tweets=(
                "burst_tweets",
                "sum"
            )
        )
        .reset_index()
    )


    # keep authors appearing in at least 2 bursts
    consistent_authors = (
        author_burst_summary[
            author_burst_summary["number_of_bursts"] >= 2
        ]
        .sort_values(
            "average_burst_contribution",
            ascending=False
        )
        .reset_index(drop=True)
    )


else:

    consistent_authors = pd.DataFrame(
        columns=[
            "author_id",
            "number_of_bursts",
            "average_burst_contribution",
            "total_burst_tweets"
        ]
    )


print(
    "\nAuthors contributing to multiple bursts:"
)

print(
    consistent_authors.head(20)
)

# authors appearing shortly before bursts

# burst_analysis contains only authors who appeared both before and during a burst.
if not burst_analysis.empty:

    early_authors = (
        burst_analysis
        .sort_values(
            "lag_minutes",
            ascending=True
        )
        .reset_index(drop=True)
    )


else:

    early_authors = pd.DataFrame(
        columns=[
            "burst_number",
            "author_id",
            "burst_contribution_pct",
            "lag_minutes"
        ]
    )


print(
    "\nAuthors tweeting shortly before bursts:"
)

print(
    early_authors[
        [
            "burst_number",
            "author_id",
            "burst_contribution_pct",
            "lag_minutes"
        ]
    ].head(20)
)

# retweet patterns during bursts

# get retweet information for tweets occurring during burst periods
burst_retweet_results = []


for burst_number, (burst_start, burst_end_date) in enumerate(burst_periods, start=1):

    burst_end = (burst_end_date + pd.Timedelta(days=1))


    # tweets during burst
    burst_tweets = df[
        (df["timestamp"] >= burst_start) &
        (df["timestamp"] < burst_end)
    ]


    if burst_tweets.empty:
        continue


    # retweets per author
    author_retweets = (
        burst_tweets
        .groupby("author_id")
        .agg(
            burst_tweets=(
                "tweet_id",
                "count"
            ),
            retweets=(
                "is_retweet",
                "sum"
            )
        )
        .reset_index()
    )


    # retweet percentage
    author_retweets["retweet_percentage"] = (
        author_retweets["retweets"] /
        author_retweets["burst_tweets"]
    ) * 100


    author_retweets["burst_number"] = (
        burst_number
    )


    burst_retweet_results.append(
        author_retweets
    )


# combine burst retweet results
if burst_retweet_results:

    burst_retweets = pd.concat(
        burst_retweet_results,
        ignore_index=True
    )

else:

    burst_retweets = pd.DataFrame(
        columns=[
            "author_id",
            "burst_tweets",
            "retweets",
            "retweet_percentage",
            "burst_number"
        ]
    )

# rank authors by retweet frequency

if not burst_retweets.empty:

    burst_retweets = (
        burst_retweets
        .sort_values(
            "retweet_percentage",
            ascending=False
        )
        .reset_index(drop=True)
    )


print(
    "\nAuthors with high retweet activity during bursts:"
)

print(
    burst_retweets.head(20)
)

# potentially influential authors

influential_authors = (
    burst_contribution[
        [
            "burst_number",
            "author_id",
            "burst_tweets",
            "total_burst_tweets",
            "burst_contribution_pct"
        ]
    ]
    .sort_values(
        "burst_contribution_pct",
        ascending=False
    )
    .reset_index(drop=True)
)

# add rank
influential_authors["rank"] = (
    influential_authors.index + 1
)

# display results
print("\nPotentially influential authors:")
print(influential_authors.head(20))

# influential authors visualization

top10 = (
    influential_authors
    .head(10)
)

plt.figure(figsize=(12, 6))

plt.bar(
    top10["author_id"].astype(str),
    top10["burst_contribution_pct"]
)

plt.xlabel("Author ID")
plt.ylabel("Burst Contribution (%)")

plt.title(
    "Top Authors Contributing to Burst Activity"
)

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

# most retweeted authors during bursts
top10_retweeted = (
    burst_retweets
    .sort_values(
        "retweets",
        ascending=False
    )
    .head(10)
)

plt.figure(figsize=(12, 6))

plt.bar(
    top10_retweeted["author_id"].astype(str),
    top10_retweeted["retweets"]
)

plt.xlabel("Author ID")
plt.ylabel("Number of Retweets")

plt.title(
    "Top 10 Most Retweeted Authors During Bursts"
)

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()