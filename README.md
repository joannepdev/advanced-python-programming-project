# Advanced Python Programming

This assignment demonstrates data analysis on a dataset consisting of Twitter data related to the tragic Mati wildfire
in 2018. 

This catastrophic wildfire was one of the deadliest in modern European history, causing significant loss of life, 
destruction of property, and widespread environmental damage. 
Social media platforms, particularly Twitter, played a pivotal role during this event, serving as a medium for information dissemination, 
public reactions, emergency communications, and the mobilization of relief efforts.

The dataset consists of tweets collected over a specified time period and includes information such as:

- **Author Information:** Anonymized identifiers for the authors of the tweets, enabling analysis of user-level activity.
- **Timestamp:** The exact time and date when each tweet was posted, facilitating temporal analysis and identification of activity bursts.
- **Geolocation Data:** If available, the geographic origin of the tweets, useful for spatial analysis 
and identifying affected regions or clusters of activity.
- **Tweet Text:** The content of the tweets, in the Greek language, which serves as the primary source for textual and sentiment analysis.
- **Engagement Metrics:** Metrics such as likes, retweets, and replies, providing insight into the public response 
and virality of specific tweets.
- **Retweet Indicators:** Markers to distinguish original tweets from retweets, which are essential for understanding content propagation 
and author influence.

Dataset Link: https://www.dropbox.com/scl/fi/y8wvktb5lefnozak13aru/mati.csv?rlkey=hl3f7wpwe6ruadgx4v0cecya0&st=uxf341rz&dl=0 

Prior to filtering tweets process, a set of eleven columns was added to the dataset, for better data preprocessing
and more detailed feature count.

## Packages

- pandas
- numpy
- re (Regular Expression)
- scikit-learn
    - metrics, such as accuracy, precision, recall and F1-score 
    (precision, recall and F1-score are not used in the current example, but kept in mind for possible future analysis - same with confusion matrix and classification report)
- matplotlib

## Filtering Irrelevant Tweets

In the current dataset, a computational mechanism on filtering irrelevant tweets was developed.
This indicates the usage of the built-in re package (Regular Expression) where symbols related to mentions or links
are removed from the tweet text, further applying clean text to every tweet.

Additionally, a list of related keywords was created to distinguish between related and unrelated tweets.

A pattern on regular expression search was also created, so that each keyword is escaped to check tweet relevance.

In the current dataset, after performing regular expression patterns, the number of total relevant tweets is 98269, 
while the number of total irrelevant tweets is 190904.

A sample of 20 tweets was analyzed to inspect tweet relevance,

![Relevance on 20 Tweets](image-1.png)

as well as irrelevance on the same number of sample tweets.

![Irrelevance on 20 Tweets](image-2.png)

A larger sample of 200 tweets was taken to calculate true positives, false positives, true negatives and false negatives 
on tweet relevance inspection.
In a sample of 200 tweets, the number of relevant tweets is 67, while the number of irrelevant tweets is 133.

Finally, the frequency of each related keyword was calculated in the whole dataset.

    --- Keyword frequencies ---
    μάτι                59859
    πυρκαγιά            15212
    φωτιά               12270
    νεκροί               7210
    ραφήνα               6310
    πυροσβεστική         5407
    πυρκαγιές            4410
    φωτιές               3967
    mati                 3433
    νεκρών               2693
    εκκένωση             1767
    πυροσβέστες          1346
    κόκκινο λιμανάκι      836
    ραφήνας               752
    φωτιάς                691
    τραυματίες            555
    πυρόπληκτων           545
    πυροσβέστης           245
    πυρόπληκτοι           243
    εγκλωβισμένοι          92
    εκκενώθηκε             91
    νέος βουτζάς           84
    διασώστες              63

## Temporal Burst Detection with Moving Averages

Over the dataset timeline, a daily tweet volume was captured.

    2018-07-23 00:00:00+00:00     3086
    2018-07-24 00:00:00+00:00    21523
    2018-07-25 00:00:00+00:00    14187
    2018-07-26 00:00:00+00:00    10057
    2018-07-27 00:00:00+00:00     7961
                                ...  
    2023-04-03 00:00:00+00:00       42
    2023-04-04 00:00:00+00:00       56
    2023-04-05 00:00:00+00:00       34
    2023-04-06 00:00:00+00:00       28
    2023-04-07 00:00:00+00:00       19

A rolling average (mean) and standard deviation have also been computed on behalf of data smoothing.

Furthermore, burst days (periods) have been identified.

    Burst days:
    timestamp
    2018-08-23 00:00:00+00:00    1216
    2018-09-04 00:00:00+00:00    1162
    2018-09-13 00:00:00+00:00    1058
    2018-09-24 00:00:00+00:00     551
    2018-09-25 00:00:00+00:00    1154
                                ... 
    2023-01-12 00:00:00+00:00      34
    2023-01-14 00:00:00+00:00     145
    2023-01-17 00:00:00+00:00     494
    2023-02-21 00:00:00+00:00     332
    2023-03-30 00:00:00+00:00     155

A total of 130 burst days have been captured.

### Daily Tweet Analysis Visualization

![Daily Tweet Analysis Visualization](image.png)

## Author Activity Ranking

A group on the `author_id` column of the dataset has been performed, in order for certain tweets to be filtered 
regarding the author of each tweet.

The metrics below have been computed:
- total tweets
- activity span
- time interval between consecutive tweets
- average interval per author

and combined each.

Based on the computed metrics, all authors have been ranked by their activity level.
A sample of 10 authors has been used to apply ranking.

    Top authors:
                        total_tweets  activity_span_hours  \
    author_id                                                
    1021434672889331712             1                  0.0   
    1292385650675781633             1                  0.0   
    1292390683295326208             1                  0.0   
    1292389616843186176             1                  0.0   
    1292389244082827265             1                  0.0   
    1292388708818329600             1                  0.0   
    1292386442816172032             1                  0.0   
    1292385836449837058             1                  0.0   
    1292385418718195712             1                  0.0   
    1292391621175250945             1                  0.0   

                        average_interval_hours  activity_score  rank  
    author_id                                                          
    1021434672889331712                     0.0             0.5     1  
    1292385650675781633                     0.0             0.5     2  
    1292390683295326208                     0.0             0.5     3  
    1292389616843186176                     0.0             0.5     4  
    1292389244082827265                     0.0             0.5     5  
    1292388708818329600                     0.0             0.5     6  
    1292386442816172032                     0.0             0.5     7  
    1292385836449837058                     0.0             0.5     8  
    1292385418718195712                     0.0             0.5     9  
    1292391621175250945                     0.0             0.5    10 

### Authors by Activity Ranking Visualization

A sample of 10 authors has been selected for visualization, each for number of tweets per author as well as activity 

![Top 10 Authors by Number of Tweets](image-4.png)

![Top 10 Authors by Activity Score](image-5.png)

## Time-of-Day Analysis

Once hour from each timestamp has been extracted, a group on the `timestamp` column has been performed to filter each tweet
regarding the time-of-day posted.

    Tweet volume by hour:
    0      2659
    1      1496
    2      1248
    3      1978
    4      4438
    5      7494
    6     10820
    7     13508
    8     14828
    9     15821
    10    16158
    11    16903
    12    17548
    13    15969
    14    15418
    15    15078
    16    15288
    17    16585
    18    18587
    19    18599
    20    18188
    21    15351
    22     9777
    23     5434

Therefore, the average tweet volume per hour has been calculated.

    Average tweet volume by hour:
    0      1.641358
    1      0.923457
    2      0.770370
    3      1.220988
    4      2.739506
    5      4.625926
    6      6.679012
    7      8.338272
    8      9.153086
    9      9.766049
    10     9.974074
    11    10.433951
    12    10.832099
    13     9.857407
    14     9.517284
    15     9.307407
    16     9.437037
    17    10.237654
    18    11.473457
    19    11.480864
    20    11.227160
    21     9.475926
    22     6.035185
    23     3.354321

High activity hours:

    18    11.473457
    19    11.480864
    20    11.227160

Low activity hours:

    0     1.641358
    1     0.923457
    2     0.770370
    3     1.220988
    4     2.739506
    23    3.354321

In the current example, the busiest hour is 19:00 (7PM) with an average of 11.48 tweets, while the quietest is 02:00 (2AM)
with an average of 0.77 tweets.

### Time-of-Day Analysis Visualization

![Average Tweet Activity by Hour of Day Visualization](image-6.png)

## Engagement Metrics Aggregation

A group on the `author_id` column of the dataset has been performed, in order to calculate engagement rate.
Then, metrics have been calculated regarding the number of total tweets, likes, retweets and replies, 
as well as top authors by engagement rate have been ranked.


                        total_tweets  total_likes  total_retweets  total_replies  \
    author_id                                                                       
    1241437448258965515             1         1945              37             98   
    1549655048023670785             1         1682               9             33   
    1550609348203773952             1         1671               7             39   
    1632983026140413956             1         1295              41            310   
    1633390615827292163             1         1037              47            468   
    1550903823996260353             1         1275              16            106   
    1550759116536152065             1         1369               4             21   
    1362135617606475778             1         1375               4             12   
    1489629610518196224             1         1315              12             45   
    1485703112346251267             1         1337               5             28   
    1425078509366566913             1         1298              14             51   
    1550730608409706498             1         1223              42             93   
    1489956699372986372             1         1292              12             47   
    1637791049199263746             1         1082              30            197   
    1594078208445628418             1         1221               6             50   
    1630821794520154113             1         1239               6             21   
    1519733933214248960             1         1227              13             16   
    1285162556068372480             1         1189               9             34   
    1551107864978153476             1          912              48            264   
    1423217916896493569             1         1011              41            148   
    ...
    1519733933214248960              1256           1256.0  
    1285162556068372480              1232           1232.0  
    1551107864978153476              1224           1224.0  
    1423217916896493569              1200           1200.0 

### Top 10 Authors by Engagement Rate Visualization

![Top 10 Authors by Engagement Rate Visualization](image-7.png)

## Time Gap Analysis Between Tweets

A group on the `author_id` column of the dataset has been performed, in order to calculate the time difference between
consecutive tweets per author as well as metrics for time gaps that will be analyzed.

The time difference between consecutive tweets was calculated for each author.
However, the dataset contains 289,173 tweets and 289,173 unique authors, meaning that each author appears only once.

There are no consecutive tweets from the same author, and therefore no valid author-level time gaps can be calculated.
Consequently, unusually short gaps (less than 1 minute), unusually long gaps (more than 1 day), and authors with irregular tweeting
patterns cannot be identified using this method.
This represents a limitation of the dataset rather than a computational error.

The author-level time-gap analysis is not applicable because the dataset does not contain repeated observations for individual authors.

### Time-Gap Analysis Visualization

Since there are time-gap limitations on the dataset, generic data visualization on authors and tweet distribution has been performed.

![Author-Tweet Distribution Visualization](image-8.png)

## Weekly Activity Patterns

In order to analyze weekly activity, the `timestamp` column was used to extract the day of the week and the ISO week of the year
for each tweet.

Prior to grouping each tweet, additional data preprocessing on days of the week has been applied.

    0: "Monday"
    1: "Tuesday"
    2: "Wednesday"
    3: "Thursday"
    4: "Friday"
    5: "Saturday"
    6: "Sunday"

as well as an identifier to link year and week has been created.

Tweets were grouped by year, week, and day of the week to calculate the total tweet volume for each combination.

    Weekly tweet volume:
        year  week  tweet_volume year_week
    0    2018    30         67290  2018-W30
    1    2018    31         18089  2018-W31
    2    2018    32          7154  2018-W32
    3    2018    33          2169  2018-W33
    4    2018    34          3368  2018-W34
    ..    ...   ...           ...       ...
    241  2023    10          2266  2023-W10
    242  2023    11          1697  2023-W11
    243  2023    12          1193  2023-W12
    244  2023    13           371  2023-W13
    245  2023    14           179  2023-W14

Then, data for the heatmap have been created, with days of the week as columns and weeks as rows.

Each cell represents the number of tweets posted on that day during the corresponding week. 
Missing combinations were treated as zero tweets rather than NaN values.

### Tweet Activity Heatmap Visualization

![Tweet Activity Heatmap](image-9.png)

According to the heatmap visualization, the top 10 most active weeks are listed.

    Top 10 most active weeks:
        year  week  tweet_volume year_week
    0    2018    30         67290  2018-W30
    1    2018    31         18089  2018-W31
    40   2019    18         16629  2019-W18
    104  2020    30         14255  2020-W30
    208  2022    29         12632  2022-W29
    158  2021    31          9978  2021-W31
    103  2020    29          8289  2020-W29
    156  2021    29          7672  2021-W29
    2    2018    32          7154  2018-W32
    52   2019    30          6961  2019-W30

as well as the top 10 least active weeks listed below.

    Top 10 least active weeks:
        year  week  tweet_volume year_week
    217  2022    38             9  2022-W38
    74   2019    52            10  2019-W52
    126  2020    52            12  2020-W52
    189  2022    10            12  2022-W10
    84   2020    10            13  2020-W10
    216  2022    37            13  2022-W37
    215  2022    36            14  2022-W36
    188  2022     9            15  2022-W09
    77   2020     3            16  2020-W03
    150  2021    23            17  2021-W23

The busiest days of the week have also been listed.

    Tweet volume by day of week:
    day_name
    Tuesday      53859
    Friday       45618
    Thursday     43822
    Wednesday    39785
    Saturday     37427
    Sunday       36010
    Monday       32652

## Author Retweet Dependency

Retweets were identified by examining tweet text for common retweet indicators `(RT prefix)`.
Each tweet was classified as:
- either a retweet
- or an original tweet

In the current example, retweets were 240755, while original tweets were 48418.

Tweets were then grouped by `author_id`to calculate number and percentage of retweets produced by each author.
Retweet-to-original content ratio was also calculated to measure each author's reliance on retweeted content, 
compared with original content.

Missing values resulting from authors with no retweets or no original tweets were handled appropriately due to the dataset limitation.
Authors were then ranked according to their retweet dependency, with higher percentages indicating a greater reliance on retweeted content.

### Author Retweet Dependency Visualization

![Distribution of Retweet Dependency Across Authors](image-10.png)

## Burst-Origin Analysis

Burst periods identified in Question 2 were used to further investigate which authors contributed to increased activity 
during these periods.

In a total of 289173 tweets, retweets were 240755, while original tweets were 48418.

For each detected burst, the burst onset and end were determined.
A six-hour preceding time window was also defined before the beginning of each burst, to identify authors who were active 
shortly before the burst occurred.

For each burst, the following metrics were calculated:

- **Burst tweets:** Number of tweets posted by each author during the burst.
- **Burst contribution percentage:** Percentage of all tweets in the burst contributed by each author.
- **Percentage of author's activity during the burst:** Percentage of the author's total tweets in the dataset 
that occurred during the burst.
- **Tweets in preceding window:** Number of tweets posted by the author during the six hours preceding the burst.
- **First tweet in preceding window:** Timestamp of the author's first tweet in the preceding six-hour period.
- **Lag time:** Time in minutes between the author's first tweet in the preceding window and the beginning of the burst.

After the burst, the authors ranked by burst contribution are listed below:

    Ranked authors by burst contribution:
        rank  burst_number            author_id  burst_tweets  total_burst_tweets  \
    0      1            35  1220207183176118273             1                   6   
    1      2            93  1494242713797079045             1                   6   
    2      3            93  1494444659942342661             1                   6   
    3      4            35  1220443542809542657             1                   6   
    4      5            35  1220427700986355712             1                   6   
    5      6            35  1220405709440987136             1                   6   
    6      7            35  1220340599494205441             1                   6   
    7      8            35  1220314484851396609             1                   6   
    8      9            93  1494387187877613568             1                   6   
    9     10            93  1494255522933096453             1                   6   
    10    11            93  1494249485274333187             1                   6   
    11    12            93  1494423856857157636             1                   6   
    12    13            96  1504912748072906752             1                   9   
    13    14            96  1504905439519117313             1                   9   
    14    15            96  1504894016483213314             1                   9   
    15    16            96  1504853058932645894             1                   9   
    16    17            96  1504852725892358146             1                   9   
    17    18            96  1504836983432036352             1                   9   
    18    19            96  1504922951061319681             1                   9   
    19    20            96  1504946814272815113             1                   9   

    burst_contribution_pct  
    ...
    16               11.111111  
    17               11.111111  
    18               11.111111  
    19               11.111111 

### Authors by Burst Contribution Visualization

![Top 10 Authors by Burst Contribution](image-11.png)

### Authors by Number of Tweets During Bursts Visualization

![Top Authors by Number of Tweets During Bursts](image-12.png)

## Identification of Potentially Influential or Manipulative Authors

The results from the burst analysis were used to identify authors who contributed significantly to periods of unusually high
tweet activity.

Authors were ranked according to their percentage contribution to each burst, calculated as the number of tweets posted by an author
during a burst divided by the total number of tweets in that burst.

The analysis also considered whether authors contributed to multiple bursts as well as their activity occurring shortly
before the beginning of a burst.
However, the dataset contains 2891173 tweets from 289173 unique authors. This means that each author appears only once. 
Therefore, repeated contributions across multiple bursts and lag-time patterns between an author's preceding activity 
and a burst could not be established.

Retweet activity during bursts was also considered as an additional indicator of information propagation.

The resulting ranked DataFrame highlights authors with the largest contributions to burst activity. 
These results indicate which authors participated in periods of increased activity, but they do not demonstrate by themselves 
that an author was influential, coordinated, or manipulative.

Given the structure of the dataset, the findings should therefore be interpreted as descriptive evidence of burst participation 
rather than evidence of intentional manipulation or coordinated behavior.

### Top Authors Contributing to Burst Activity Visualization 

![Top Authors Contributing to Burst Activity](image-13.png)

### Most Retweeted Authors Visualization

![Top 10 Most Retweeted Authors During Bursts](image-14.png)


