
### NOTE: Full script takes several minutes to run due to 
### large computational effort from matrix factorization


#' ---
#' title: "MovieLens Rating Prediction"
#' author: "Keagan Wall"
#' date: "`r format(Sys.Date(), '%B %d, %Y')`"
#' output: pdf_document
#' urlcolor: blue
#' header-includes:
#'   - \usepackage{fvextra}
#'   - \DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\}}
#' ---
#' 
#' # Overview 
#' 
#' This project builds a movie recommendation system that predicts how a user
#' will rate a movie, using the MovieLens dataset. The dataset contains ~10 million ratings: each with a user ID, movie ID, rating (0.5 to 5 stars, in half-star increments), timestamp, movie title, and the movie's genres. Following the course setup code, the data is split into an `edx` set (about 9 million ratings from about 70,000 users on about 10,700 movies), used for all model development, and a `final_holdout_test` set (about 1 million ratings), used only to report final results.
#' 
#' Our goal is to minimize the root mean squared error (RMSE) between predicted
#' and actual ratings on the `final_holdout_test` set.
#' 
#' The key steps were:
#' 
#' 1. **Data cleaning and setup:** checking data quality, converting timestamps
#' to dates and creating indicator variable columns for each genre.
#' 2. **Data exploration:** testing whether time, genre, user, and movie are each related to ratings.
#' 3. **Baseline models:** building up from a model that predicts the overall
#' average rating, adding movie, user, time, and genre effects one at a time.
#' 4. **Regularization of models:** shrinking movie and user effects that are based on few ratings, with the amount of shrinkage tuned on a separate test set.
#' 5. **Matrix factorization:** using the `recosystem` package to learn hidden patterns in which users like which movies, with its settings tuned by cross-validation.
#' 
#' All model choices were made by splitting `edx` into its own training and test sets. The final matrix factorization model achieved an RMSE of ~0.776 on the `final_holdout_test` set, compared to about 1.061 for the naive model and ~0.865 for the best baseline model.
#' 
#' \newpage
#' 
#' # Methods and Analysis
#' ## 0) Initial Setup: Create edx and final_holdout_test sets
#' 
#' Link to the course website and code shown below: 
#' 
#' [MovieLens Setup Code](https://learning.edx.org/course/course-v1:HarvardX+PH125.9x+1T2026/block-v1:HarvardX+PH125.9x+1T2026+type@sequential+block@e8800e37aa444297a3a2f35bf84ce452/block-v1:HarvardX+PH125.9x+1T2026+type@vertical+block@e9abcdd945b1416098a15fc95807b5db)
#' 
## ----setup, include=FALSE------------------------------
options(width = 80)
knitr::opts_chunk$set(message = FALSE, warning = FALSE,
                      cache = TRUE, cache.lazy = FALSE, autodep = TRUE)

#' 
## ----create-edx-final-holdout, warning=FALSE, cache=TRUE, cache.lazy=FALSE, message=FALSE----
# Note: this process could take a couple of minutes

if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

suppressPackageStartupMessages({
library(tidyverse)
library(caret)
})
# MovieLens 10M dataset:
# https://grouplens.org/datasets/movielens/10m/
# http://files.grouplens.org/datasets/movielens/ml-10m.zip

options(timeout = 120)

dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

# Final hold-out test set will be 10% of MovieLens data
set.seed(1, sample.kind="Rounding") # if using R 3.6 or later
# set.seed(1) # if using R 3.5 or earlier
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Make sure userId and movieId in final hold-out test set are also in edx set
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Add rows removed from final hold-out test set back into edx set
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)

#' 
#' 
#' 
#' ## 1) Load Libraries & Create Functions
#' 
## ----libraries-functions, cache=FALSE------------------
library(tidyverse)
library(caret)
library(dplyr)
if(!require(janitor)) install.packages("janitor", repos = "http://cran.us.r-project.org")
if(!require(recosystem)) install.packages("recosystem", repos = "http://cran.us.r-project.org")
library(janitor)
library(recosystem)


## 1) Create RMSE function
RMSE <- function(true_ratings, predicted_ratings){
  sqrt(mean((true_ratings - predicted_ratings)^2))
}

## 2) Create function that makes a 0/1 genre column for all unique genres in the "genres" column
  ## i.e. a movie listed with genres "Action|Comedy|Drama|" inherits a 1 for each is_action, is_comedy, and is_drama columns, and inherits a 0 for all other genre options columns
make_genre_df <- function(genres_vec, genre_list = unique_genres) {
  genre_df <- data.frame(
    sapply(genre_list, function(g) as.integer(grepl(g, genres_vec, fixed = TRUE)))
  )
  colnames(genre_df) <- paste0("is_", genre_list)
  clean_names(genre_df)
}

#' 
#' ## 2) Data Quality Checks
#' 
## ----data-quality-checks1------------------------------
## Check structure
str(edx, strict.width="cut") ## timestamp in integer format - needs to be as Date

#' str() function reveals timestamp column is in integer format. We will change it to be as date and convert that date into a numeric for modeling as needed.
#' 
## ----data-quality-checks2------------------------------
## Title text uniqueness by movieID
sum(edx %>%
  group_by(movieId) %>%
  reframe(
    distinct_title_count = n_distinct(title)
  ) %>%
  pull(distinct_title_count) != 1)

#' Quick string uniqueness check. No movieIds have duplicate titles. 
#' 
## ----data-quality-checks3------------------------------
## Check if any values in the dataset are NA
sum(is.na(edx))

#' No NA values exist in the dataset.
#' 
#' ## 3) Data Setup
#' 
## ----data-setup, cache=TRUE, cache.lazy=FALSE----------
## 1) Create logical variables for all unique genres to give to the make_genre_df() function
unique_genres <- unique(unlist(str_split(edx$genres, '\\|'))) 

## 2) Make timestamp a Date variable and create numerated week variable
edx <- mutate(edx, datetime = as_datetime(timestamp))
edx <- edx %>%
  mutate(
    week_number = as.numeric(round_date(datetime, unit = "week"))
  )

#' 
#' ## 4) Data Exploration
#' 
#' As a start, we should investigate if there is an obvious correlation / relationship between the predictor variables we may use and their corresponding ratings. 
#' 
#' ### Investigate time correlation
## ----proving-need-time, cache=TRUE, cache.lazy=FALSE----
edx %>% 
  mutate(
    yeartime = lubridate::year(datetime)
  ) %>%
  group_by(yeartime) %>%
  reframe(
    avg_rating_by_year = mean(rating),
    rating_count = n()
  ) %>%
  filter(
    rating_count > 2 ## Removes outlier 1995 year with only 2 ratings
  ) %>%
  ggplot(aes(x=yeartime, y=avg_rating_by_year)) +
  geom_smooth() +
  labs(
    title = "Average Movie Rating by Year",
    y = "Average Rating",
    x = "Year"
  ) +
  theme_minimal()

#' 
#' There seems to be an underlying non-linear curve association. Local non-linear regression, gamLoess, may prove useful for improving RMSE. 
#' 
#' ### Investigate genre correlation
## ----proving-need-genre, cache=TRUE, cache.lazy=FALSE----
avg_rating_by_genre <- edx %>% 
  group_by(genres) %>%
  reframe(
    avg_rating_by_genre = mean(rating),
    rating_count = n()
  ) %>%
  filter(
    rating_count >= 1000 ## Removes genres with less than 1000 ratings
  ) 

edx_common_genres <- edx %>%
  semi_join(avg_rating_by_genre, by = "genres")

## One-way ANOVA: does the average rating differ across genre combinations?
  ## Low p-value = yes
oneway.test(rating ~ genres, data = edx_common_genres, var.equal = TRUE)

#' 
#' A one-way ANOVA test between genres and rating has a statistically significant p-value. Accounting for genres in our model should improve RMSE. 
#' 
#' ### Investigate user correlation
## ----proving-need-user, cache=TRUE, cache.lazy=FALSE----
avg_rating_by_user <- edx %>% 
  group_by(userId) %>%
  reframe(
    avg_rating_by_user = mean(rating),
    rating_count = n()
  ) %>%
  filter(
    rating_count >= 1000 ## Removes users with less than 1000 movie ratings
  ) 

edx_common_users <- edx %>%
  semi_join(avg_rating_by_user, by = "userId")

## One-way ANOVA: does the average rating differ across unique users?
## Low p-value = yes
oneway.test(rating ~ userId, data = edx_common_users, var.equal = TRUE)

#' 
#' A one-way ANOVA test between users and rating has a statistically significant p-value. Accounting for users in our model should improve RMSE. 
#' 
#' ### Investigate movie correlation
## ----proving-need-movie, cache=TRUE, cache.lazy=FALSE----
avg_rating_by_movie <- edx %>% 
  group_by(movieId) %>%
  reframe(
    avg_rating_by_movie = mean(rating),
    rating_count = n()
  ) %>%
  filter(
    rating_count >= 5000 ## Removes movies with less than 5000 ratings
  ) 

edx_common_movies <- edx %>%
  semi_join(avg_rating_by_movie, by = "movieId")

## One-way ANOVA: does the average rating differ across unique movies?
## Low p-value = yes
oneway.test(rating ~ movieId, data = edx_common_movies, var.equal = TRUE)

#' 
#' Again, a one-way ANOVA test between movies and rating has a statistically significant p-value. Accounting for movies in our model should improve RMSE.
#' 
#' All 4 variables: 
#' 
#' - timestamp
#' - genres 
#' - userId
#' - movieId 
#' 
#' show evidence of a correlation with rating. We will account for all 4 in our final model. 
#' 
#' To create the following models, we will first partition our edx dataframe into a train and test set. 
#' 
#' ## Model Creation
#' ### Create our Test / Train Dataframes
## ----train-test-split----------------------------------
set.seed(1, sample.kind = "Rounding")
test_index <- createDataPartition(y = edx$rating, times = 1, p = 0.1, list = FALSE)
train_set <- edx[-test_index, ]
temp <- edx[test_index, ]

## Keep only users and movies that also appear in train_set
test_set <- temp %>%
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

## Put the removed rows back into train_set
removed <- anti_join(temp, test_set)
train_set <- rbind(train_set, removed)

#' 
#' ## Create models 
#' 
#' Models are evaluated using the root mean squared error (RMSE):
#' 
#' $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{u,i} \left(\hat{y}_{u,i} - y_{u,i}\right)^2}$$
#' 
#' where $y_{u,i}$ is the rating user $u$ gave movie $i$, $\hat{y}_{u,i}$ is the predicted rating, and $N$ is the number of ratings. RMSE can be read like a typical prediction error in stars: an RMSE of 1 means predictions are typically off by about one star.
#' 
#' ### Naive model
#' First, we will test a "naive" model that predicts the same rating for every
#' user and movie: the overall average rating $\mu$.
#' 
#' $$Y_{u,i} = \mu + \varepsilon_{u,i}$$
#' 
#' Here $\varepsilon_{u,i}$ is random error, and $\mu$ is estimated by the average of all ratings in the training set.
## ----naive-model, warning=FALSE, message=FALSE, cache=TRUE, cache.lazy=FALSE----
## Calculate overall mean
mu <- mean(train_set$rating)

naive_predicted_rankings <- test_set %>%
  mutate(pred = mu)

RMSE(naive_predicted_rankings$pred, naive_predicted_rankings$rating)

#' Our naive model has an RMSE of ~1.06. We will use this as a baseline to determine the impact of accounting for our other variables. 
#' 
#' ### Basic models
#' We then add effects one at a time. Each effect is estimated from the residuals
#' left over after the effects before it.
#' 
#' - **Movie effect** $b_i$: some movies are rated higher than others on average. It is estimated as the average residual for each movie: $\hat{b}_i = \frac{1}{n_i} \sum_{u} (y_{u,i} - \hat{\mu})$, where $n_i$ is the number of ratings for movie $i$.
#' - **User effect** $b_u$: some users rate more generously than others. It is
#' estimated as each user's average residual after removing the movie effect: $\hat{b}_u = \frac{1}{n_u} \sum_{i} (y_{u,i} - \hat{\mu} - \hat{b}_i)$.
#' - **Time effect** $f(d_{u,i})$: a smooth function of the week $d_{u,i}$ in
#' which the rating was made, fit with loess (local regression) to the average residual in each week. Its smoothing settings are tuned with `gamLoess`.
#' - **Genre effect** $\sum_{k=1}^{K} x_{u,i}^k \beta_k$: one effect $\beta_k$ per genre, where $x_{u,i}^k = 1$ if movie $i$ belongs to genre $k$. A movie in several genres receives the sum of their effects. The $\beta_k$ are estimated with a linear regression of the residuals on the genre indicators.
#' 
#' Together, these give the full basic model:
#' 
#' $$Y_{u,i} = \mu + b_i + b_u + f(d_{u,i}) + \sum_{k=1}^{K} x_{u,i}^k \beta_k + \varepsilon_{u,i}$$
#' 
## ----basic-models-movie, warning=FALSE, message=FALSE, cache=TRUE, cache.lazy=FALSE----
## 1) Get effect of movie and test RMSE
rating_diff_by_movie <- train_set %>%
  group_by(movieId) %>%
  reframe(
    b_movie = mean(rating - mu)
  )

m_predicted_rankings <- test_set %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  mutate(pred = mu + b_movie)

RMSE(m_predicted_rankings$pred, m_predicted_rankings$rating) 

#' Our model accounting for movieId has an RMSE of ~0.943. A solid improvement of ~11% from our naive model RMSE.
#' 
#' 
## ----basic-models-user, warning=FALSE, message=FALSE, cache=TRUE, cache.lazy=FALSE----
## 2) Get effect of user and add to movie model
rating_diff_by_movie_user <- train_set %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  group_by(userId) %>%
  reframe(
    b_user = mean(rating - mu - b_movie)
  )

m_u_predicted_rankings <- test_set %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user, by = 'userId') %>%
  mutate(pred = mu + b_movie + b_user)

RMSE(m_u_predicted_rankings$pred, m_u_predicted_rankings$rating) 

#' Our model accounting for movieId and userId has an RMSE of ~0.865. Again, a solid improvement of ~8% from our movie model RMSE (~18% improvement from naive model).
#' 
#' 
## ----basic-models-time, warning=FALSE, message=FALSE, cache=TRUE, cache.lazy=FALSE----
## 3) Get effect of time and add (smooth function) to movie/user model
time_data <- train_set %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user, by = 'userId') %>%
  group_by(week_number) %>%
  reframe(
    residual_time = mean(rating - mu - b_movie - b_user)
  ) %>%
  mutate(
    week_number = week_number
  )

time_loess <- caret::train(
  residual_time ~ week_number,
  data = time_data, 
  method = 'gamLoess'
)

time_loess$bestTune

time_loess_final <- loess(residual_time ~ week_number,
                          data = time_data, 
                          span = time_loess$bestTune$span, 
                          degree = time_loess$bestTune$degree)

## Fit movie, user, time model 
predicted_rankings_m_u_t <- train_set %>%
  mutate(
    week = round_date(as_datetime(timestamp), unit = "week")
  ) %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user, by = 'userId') %>%
  mutate(
    b_time = predict(time_loess_final, newdata = data.frame(week_number = as.numeric(week))),
    pred = mu + b_movie + b_user + b_time 
  )

## Test the movie, user, time model on the test set
m_u_t_test_predicted_rankings <- test_set %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user, by = 'userId') %>%
  mutate(
    b_time = predict(time_loess_final, newdata = data.frame(week_number = week_number)),
    pred = mu + b_movie + b_user + b_time
  )

RMSE(m_u_t_test_predicted_rankings$pred, m_u_t_test_predicted_rankings$rating)

#' 
#' Our model accounting for timestamp, movieId, and userId has an RMSE of
#' `r round(RMSE(m_u_t_test_predicted_rankings$pred, m_u_t_test_predicted_rankings$rating), 4)`, almost no change from our movieId and userId model. Time does not seem like a very important factor from these findings.
#' 
#' 
## ----basic-models-genre, warning=FALSE, message=FALSE, cache=TRUE, cache.lazy=FALSE----
## 4) Get effect of genre and add (categorical, multiple values)
genre_train <- make_genre_df(train_set$genres)

genre_train$resid <- predicted_rankings_m_u_t$rating - predicted_rankings_m_u_t$pred

## Fit genre model
genre_lm <- lm(resid ~ 0 + ., data = genre_train)

#' 
#' ## Test Initial Model
#' 
#' Next, we will utilize each of the models above to create a model that takes into account all of timestamp, userId, movieId, and genres and test its RMSE.
#' 
## ----models-pre-regularization, cache=TRUE, cache.lazy=FALSE----
## Full model: 
  ## Movie effect
  ## User effect
  ## Time effect
  ## Genre effect

predicted_rankings <- test_set %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user, by = 'userId') %>%
  mutate(
    b_time  = predict(time_loess_final, newdata = data.frame(week_number = week_number )),
    b_genre = predict(genre_lm, newdata = make_genre_df(genres)),
    pred = mu + b_movie + b_user + b_time + b_genre
  )

RMSE(predicted_rankings$pred, predicted_rankings$rating)

#' 
#' We achieve an RMSE of ~0.865. A fine result, but about the same as our timestamp, movieId, and userId model. Like timestamp, genres does not seem like an impactful factor here either.
#' 
#' There are several steps we can take to achieve a better score, including regularization. Many movies and users only have a few ratings, accounting for this lower sample size - and thus greater variance - can be done via regularization. 
#' 
#' ## Regularization
#' 
#' Firstly, we can show that many movies and users have few ratings. 
#' 
## ----regularization-movie1, warning=FALSE--------------
## Distribution of movies
train_set %>% 
  group_by(movieId) %>%
  reframe(
    n_ratings = n()
  ) %>%
  ggplot(aes(x=n_ratings)) +
  geom_histogram(bins = 100) +
  scale_x_log10() +
  labs(
    title = "Number of Ratings by Movie",
    x = "Number of Ratings",
    y = "Number of Movies with n many Ratings",
  ) +
  theme_minimal()

#' We can see that we have a significant number of movies with very few ratings (<100) as well as many with thousands of ratings. 
#' 
## ----regularization-movie2, warning=FALSE--------------
## How many movies have only a few ratings?
nrow(train_set %>% 
  group_by(movieId) %>%
  reframe(
    n_ratings = n()
  ) %>%
  filter(
    n_ratings < 100
  )) 


#' In fact, over 5000 movies have less than 100 user ratings. 
#' 
#' Similarly, 
## ----regularization-user1, warning=FALSE---------------
## Distribution of users
train_set %>% 
  group_by(userId) %>%
  reframe(
    n_ratings = n()
  ) %>%
  ggplot(aes(x=n_ratings)) +
  geom_histogram(bins = 100) +
  scale_x_log10() +
  labs(
    title = "Number of Ratings by User",
    x = "Number of Ratings",
    y = "Number of Users with n many Ratings",
  ) +
  theme_minimal()

#' We can see that we have a significant number of users with very few ratings (<50) as well as several with hundreds of ratings.
#' 
## ----regularization-user2, warning=FALSE---------------
nrow(train_set %>% 
   group_by(userId) %>%
   reframe(
     n_ratings = n()
   ) %>%
   filter(
     n_ratings < 25
   )) 

#' In fact, over 10000 users have less than 25 movie ratings. 
#' 
#' Effects estimated from only a few ratings are unreliable: a movie rated once
#' with 5 stars would get a large positive effect from a single opinion.
#' Regularization addresses this by adding a penalty $\alpha$ to the denominator,
#' which shrinks effects based on few ratings toward zero:
#' 
#' $$\hat{b}_i(\alpha) = \frac{1}{n_i + \alpha} \sum_{u} \left(y_{u,i} - \hat{\mu}\right)$$
#' 
#' $$\hat{b}_u(\alpha) = \frac{1}{n_u + \alpha} \sum_{i} \left(y_{u,i} - \hat{\mu} - \hat{b}_i\right)$$
#' 
#' When $n_i$ is large, $\alpha$ has almost no effect, so well-rated movies and
#' active users are barely changed. When $n_i$ is small, $\alpha$ pulls the
#' estimate toward zero, meaning toward the overall average. We choose $\alpha$
#' separately for movies and users by testing a range of values and keeping the
#' one with the lowest RMSE on the test set.
#' 
#' ### Get overall mean first (regardless of variables)
## ----regularization-process-mu, warning=FALSE----------
mu <- mean(train_set$rating)

#' 
#' ### 1) Regularize movieId 
#' 
#' We will test several values of alpha to find the one that minimizes RMSE:
## ----regularization-process-movie1, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
alphas <- seq(from=1, to=3, by=0.1) ## Try possible alpha values 

rmse_movie_func <- function(alpha) {
  rating_diff_by_movie_regularized <- train_set %>%
    group_by(movieId) %>%
    summarize(b_movie = sum(rating - mu) / (n() + alpha))
  
  predicted_rankings <- test_set %>%
    left_join(rating_diff_by_movie_regularized, by = 'movieId') %>%
    mutate(
      pred = mu + b_movie
    )
  
  RMSE(predicted_rankings$pred, test_set$rating) 
}

rmses_by_alpha_movie <- data.frame(
  alphas = alphas, 
  rmses = sapply(FUN = rmse_movie_func, alphas)
) %>% arrange(rmses) 

rmses_by_alpha_movie %>% ggplot(aes(x=alphas, y=rmses)) +
  geom_line() +
  labs(
    title = "Movie Effect",
    x = "Alpha Value",
    y = "RMSE Value",
  ) +
  theme_minimal()

alpha_movie <- rmses_by_alpha_movie[which.min(rmses_by_alpha_movie$rmses),1]

rmses_by_alpha_movie[which.min(rmses_by_alpha_movie$rmses),1]

#' Our best alpha is 1.6.
#' 
#' We will use this value for the regularized movie model:
#' 
## ----regularization-process-movie2, warning=FALSE------
## Fit model
rating_diff_by_movie_regularized <- train_set %>% 
  group_by(movieId) %>%
  summarize(b_movie = sum(rating - mu) / (n() + alpha_movie))

#' 
#' ### 2) Regularize userId
#' 
#' Again, we will test several values of alpha to find the one that minimizes RMSE:
## ----regularization-process-user1, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
alphas <- seq(from=4, to=6, by=0.1)

rmse_movie_user_func <- function(alpha) {
  rating_diff_by_movie_user_regularized <- train_set %>%
    left_join(rating_diff_by_movie_regularized, by = 'movieId') %>%
    group_by(userId) %>%
    summarize(b_user = sum(rating - mu - b_movie) / (n() + alpha))
  
  predicted_rankings <- test_set %>%
    left_join(rating_diff_by_movie_regularized, by = 'movieId') %>%
    left_join(rating_diff_by_movie_user_regularized, by = 'userId') %>%
    mutate(
      pred = mu + b_movie + b_user
    )
  
  RMSE(predicted_rankings$pred, test_set$rating) 
}

rmses_by_alpha_movie_user <- data.frame(
  alphas = alphas, 
  rmses = sapply(FUN = rmse_movie_user_func, alphas)
) %>% arrange(rmses) 

rmses_by_alpha_movie_user %>% ggplot(aes(x=alphas, y=rmses)) +
  geom_line() +
  labs(
    title = "User Effect",
    x = "Alpha Value",
    y = "RMSE Value",
  ) +
  theme_minimal()

alpha_user <- rmses_by_alpha_movie_user[which.min(rmses_by_alpha_movie_user$rmses),1]

rmses_by_alpha_movie_user[which.min(rmses_by_alpha_movie_user$rmses),1]

#' Our best alpha is 5.0.
#' 
#' We will use this value for the regularized user (and movie) model:
## ----regularization-process-user2, warning=FALSE-------
## Fit model
rating_diff_by_movie_user_regularized <- train_set %>%
  left_join(rating_diff_by_movie_regularized, by = 'movieId') %>%
  group_by(userId) %>%
  summarize(b_user = sum(rating - mu - b_movie) / (n() + alpha_user)) 

#' 
#' ### 3) Train time on regularized movie + user model
#' 
#' No regularization here. 
## ----regularization-process-time, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
train_reg <- train_set %>%
  left_join(rating_diff_by_movie_regularized, by = "movieId") %>%
  left_join(rating_diff_by_movie_user_regularized, by = "userId") %>%
  mutate(resid_mu = rating - mu - b_movie - b_user)

time_data_reg <- train_reg %>%
  group_by(week_number) %>%
  summarize(residual_time = mean(resid_mu))

## Tune the time model on the regularized residuals
time_loess_reg_tune <- caret::train(
  residual_time ~ week_number,
  data = time_data_reg,
  method = "gamLoess"
)

time_loess_reg_tune$bestTune

time_loess_reg <- loess(residual_time ~ week_number,
                        data = time_data_reg,
                        span = time_loess_reg_tune$bestTune$span,
                        degree = time_loess_reg_tune$bestTune$degree)

#' 
#' ### 4) Train genre on regularized time + movie + user model
#' 
#' No regularization here.
## ----regularization-process-genre, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
## Genre effect on what's left after time
genre_train_reg <- make_genre_df(train_reg$genres)
genre_train_reg$resid <- train_reg$resid_mu -
  predict(time_loess_reg, newdata = data.frame(week_number = train_reg$week_number))

genre_lm_reg <- lm(resid ~ 0 + ., data = genre_train_reg)

#' 
#' ### Create & Test Models Post-Regularization of movieId and userId
#' 
## ----models-post-regularization, cache=TRUE, cache.lazy=FALSE----
## Full model: 
  ## Movie effect (regularized)
  ## User effect (regularized)
  ## Time effect (tuned post movie/user-regularization)
  ## Genre effect (tuned post movie/user-regularization)

predicted_rankings_regularized <- test_set %>%
  left_join(rating_diff_by_movie_regularized, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user_regularized, by = 'userId') %>%
  mutate(
    b_time  = predict(time_loess_reg, newdata = data.frame(week_number = week_number )),
    b_genre = predict(genre_lm_reg, newdata = make_genre_df(genres)),
    pred = mu + b_movie + b_user + b_time + b_genre
  )

RMSE(predicted_rankings_regularized$pred, predicted_rankings_regularized$rating)

#' We achieve an RMSE of 0.8641. A slightly better result than the non-regularized model (RMSE = 0.8646007). Our next step will be to utilize Matrix Factorization to account for groups of users possibly having similar rating patterns, as well as groups of movies having similar rating patterns.
#' 
#' ## Matrix Factorization
#' 
#' The basic models treat every user the same way apart from a single overall
#' offset: they cannot capture that one user loves action movies while another
#' prefers dramas. Matrix factorization addresses this by finding hidden patterns
#' in the ratings.
#' 
#' Picture the ratings as a matrix with one row per user and one column per
#' movie, mostly empty since each user has rated only a few movies. Matrix
#' factorization represents each user $u$ by a vector of $k$ hidden factors $p_u$
#' and each movie $i$ by a vector of $k$ factors $q_i$, and predicts a rating as
#' their dot product:
#' 
#' $$\hat{y}_{u,i} = p_u^\top q_i$$
#' 
#' The factors are not defined in advance. The model learns them from the data,
#' but they often correspond to recognizable qualities, such as how serious or
#' action-heavy a movie is, along with how much each user likes those qualities.
#' A user and movie whose factors line up get a high predicted rating.
#' 
#' The factors are learned by minimizing the squared prediction error over the
#' ratings that actually exist, plus L2 penalties that keep the factors from
#' overfitting:
#' 
#' $$\min_{P, Q} \sum_{(u,i)\ \text{observed}} \left(y_{u,i} - p_u^\top q_i\right)^2 + \lambda_p \sum_u \|p_u\|^2 + \lambda_q \sum_i \|q_i\|^2$$
#' 
#' This is solved with stochastic gradient descent. Unlike PCA or SVD, this
#' approach never fills in the missing ratings, which make up about 99% of the
#' matrix; it fits only the observed ones.
#' 
#' In the `recosystem` package, the settings map to this model as follows:
#' `dim` is the number of factors $k$, `costp_l2` and `costq_l2` are the
#' penalties $\lambda_p$ and $\lambda_q$, `lrate` is the gradient descent step
#' size, and `niter` is the number of passes through the data.
#' 
#' As we saw earlier, userId and movieId both improved our RMSE significantly, while accounting for timestamp and genres did very little. As such, we will use matrix factorization on userId and movieId. 
#' 
#' 
#' Our textbook recommends the package "recommenderlab" but my research suggests using "recosystem" is a better fit here.
## ----matrix-factorization1, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
if(!require(recosystem)) install.packages("recosystem", repos = "http://cran.us.r-project.org")
set.seed(1, sample.kind = "Rounding")

## Convert the data to recosystem format
train_reco <- data_memory(train_set$userId, train_set$movieId,
                          rating = train_set$rating, index1 = TRUE)
test_reco  <- data_memory(test_set$userId, test_set$movieId,
                          rating = test_set$rating, index1 = TRUE)

## Create our model object
r <- Reco()


#' 
#' Now that our data is set up, we can begin tuning our variables via cross-validation on our training set. We are looking to set a range for each parameter so that our best tune (reco_tune$min) falls within the specified range - and not at either endpoint.
#' 
## ----matrix-factorization2, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
## Tune k, lambdas, and learning rate with cross-validation on train_set
reco_tune <- r$tune(train_reco, opts = list(
  dim = c(60, 70, 80),
  costp_l2 = c(0.005, 0.01, 0.1),
  costq_l2 = c(0.01, 0.1, 0.15),
  costp_l1 = 0,
  costq_l1 = 0,
  lrate = c(0.1, 0.2),
  niter = 10,
  nthread = 4
))
reco_tune$min   # best settings

#' \newpage
## ----matrix-factorization2_5, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
reco_tune$res %>%
  group_by(dim) %>%
  summarize(best_rmse = min(loss_fun)) 

#' 
#' All three values give nearly identical cross-validated RMSE (within about 0.0006), and the best value changed between tuning runs, so these differences are within the run-to-run variation of the model. An earlier run testing 70, 100, 150, and 200 factors found that larger values performed worse. We therefore use 70 factors. The learning rate landed at the low edge of its range, which is fine to leave as is, since it mainly affects how quickly gradient descent converges rather than the quality of the final model.
#' 
#' We fit the model with these settings.
#' 
## ----matrix-factorization3, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
reco_opts <- list(
  dim = 70,
  costp_l2 = 0.01,
  costq_l2 = 0.1,
  costp_l1 = 0,
  costq_l1 = 0,
  lrate = 0.1
)

#' Next we are going to figure out what the optimal number of iterations (niter) is for the matrix factorization model. 
#' 
## ----matrix-factorization4, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
## Fit p and q with best settings and different n iterations
niters <- c(10, 20, 30)

rmses_by_niter <- data.frame(
   niter = niters,
   rmse = sapply(niters, function(n) {
     set.seed(1, sample.kind = "Rounding")
     r$train(train_reco, opts = c(reco_opts, niter = n, nthread = 6, verbose = FALSE))
     pred <- r$predict(test_reco, out_memory())
     pred <- pmin(pmax(pred, 0.5), 5)
     RMSE(pred, test_set$rating)
   })
 )

rmses_by_niter

#' Our best number of iterations is 20 as it minimizes our RMSE. Any higher and we may get into the overfitting range as RMSE is increasing. 
#' 
#' Our best RMSE is ~0.78, a significant improvement from our best model previously. This is well below the threshold we are looking for (RMSE < 0.86490), so I am comfortable accepting it as our final model and testing its RMSE against our final_holdout_test.
#' 
#' \newpage
#' 
#' # Results
#' 
#' Now it is time to predict all of our models on the final_holdout_test and compare their RMSEs. 
#' 
#' ## Naive Model
## ----predictions-naive, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
mu <- mean(train_set$rating)

final_naive_predicted_rankings <- final_holdout_test %>%
  mutate(pred = mu)

RMSE(final_naive_predicted_rankings$pred, final_naive_predicted_rankings$rating)

#' The Naive Model ends with a final RMSE of ~1.061 against the final_holdout_test. 
#' 
#' ## Movie-only Basic Model
## ----predictions-movie-basic, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
final_m_predicted_rankings <- final_holdout_test %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  mutate(pred = mu + b_movie )

RMSE(final_m_predicted_rankings$pred, final_m_predicted_rankings$rating) 

#' The Non-Regularized Movie-only Basic Model ends with a final RMSE of ~0.944 against the final_holdout_test. A significant improvement to the Naive Model. 
#' 
#' ## Movie + User Basic Model
## ----predictions-movie-user-basic, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
final_m_u_predicted_rankings <- final_holdout_test %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user, by = 'userId') %>%
  mutate(pred = mu + b_movie + b_user)

RMSE(final_m_u_predicted_rankings$pred, final_m_u_predicted_rankings$rating) 

#' The Non-Regularized Movie + User Basic Model ends with a final RMSE of ~0.866 against the final_holdout_test. A significant improvement to the Naive Model and the Movie-only Basic Model. 
#' 
#' ## Non-Regularized Full Basic Model
## ----predictions-full-basic-nonreg, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
final_predicted_rankings_nonregularized <- final_holdout_test %>%
  left_join(rating_diff_by_movie, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user, by = 'userId') %>%
  mutate(
    week_number = as.numeric(round_date(as_datetime(timestamp), unit = "week")),
    b_time  = predict(time_loess_final, newdata = data.frame(week_number = week_number )),
    b_genre = predict(genre_lm, newdata = make_genre_df(genres)),
    pred = mu + b_movie + b_user + b_time + b_genre
  )

RMSE(final_predicted_rankings_nonregularized$pred, final_predicted_rankings_nonregularized$rating)

#' The Non-Regularized Basic Model ends with a final RMSE of ~0.866 against the final_holdout_test. Not a significant improvement to our best model thus far.
#' 
#' ## Regularized Full Basic Model
## ----predictions-basic-reg, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
final_predicted_rankings_regularized <- final_holdout_test %>%
  left_join(rating_diff_by_movie_regularized, by = 'movieId') %>%
  left_join(rating_diff_by_movie_user_regularized, by = 'userId') %>%
  mutate(
    week_number = as.numeric(round_date(as_datetime(timestamp), unit = "week")),
    b_time  = predict(time_loess_reg, newdata = data.frame(week_number = week_number )),
    b_genre = predict(genre_lm_reg, newdata = make_genre_df(genres)),
    pred = mu + b_movie + b_user + b_time + b_genre
  )

RMSE(final_predicted_rankings_regularized$pred, final_predicted_rankings_regularized$rating)

#' The Regularized Basic Model ends with a final RMSE of ~0.865 against the final_holdout_test. Again, not a significant improvement to our best model thus far.
#' 
#' ## Matrix Factorization Model Predictions
## ----predictions-mf, warning=FALSE, cache=TRUE, cache.lazy=FALSE----
## Format data
edx_reco   <- data_memory(edx$userId, edx$movieId,
                          rating = edx$rating, index1 = TRUE)
final_reco <- data_memory(final_holdout_test$userId, final_holdout_test$movieId,
                          rating = final_holdout_test$rating, index1 = TRUE)

## Train the final model
set.seed(1, sample.kind = "Rounding")
r$train(edx_reco, opts = c(reco_opts, niter = 20, nthread = 6, verbose=F))

## Make predictions from the final model 
final_pred <- r$predict(final_reco, out_memory())
final_pred <- pmin(pmax(final_pred, 0.5), 5)

RMSE(final_pred, final_holdout_test$rating)

#' The Matrix Factorization model ends with a final RMSE of ~`r round(RMSE(final_pred, final_holdout_test$rating), 4)` against the final_holdout_test. Our best, and final, model in terms of RMSE performance.
#' 
#' \newpage
#' 
#' ## Comparison of all Models
## ----final-rmse-table----------------------------------
final_rmse_table <- data.frame(
  model = c('Naive Model',
            'Movie-only Basic Model',
            'Movie + User Basic Model',
            'Non-Regularized Basic Model', 
            'Regularized Basic Model',
            'Matrix Factorized Model'),
  rmse = c(RMSE(final_naive_predicted_rankings$pred, final_naive_predicted_rankings$rating), 
           RMSE(final_m_predicted_rankings$pred, final_m_predicted_rankings$rating),
           RMSE(final_m_u_predicted_rankings$pred, final_m_u_predicted_rankings$rating),
           RMSE(final_predicted_rankings_nonregularized$pred, final_predicted_rankings_nonregularized$rating),
           RMSE(final_predicted_rankings_regularized$pred, final_predicted_rankings_regularized$rating),
           RMSE(final_pred, final_holdout_test$rating)
           )
)

print(final_rmse_table)

#' 
#' \newpage
#' 
#' # Conclusion
#' 
#' This project developed a movie rating prediction model using the MovieLens
#' dataset. Starting from a naive model that predicts the overall average rating for every movie (RMSE of about 1.061), adding movie and user effects reduced RMSE to about 0.866. Time and genre effects, despite showing statistically significant relationships with ratings during exploration, added almost nothing once movie and user effects were in the model. Regularization gave a small further improvement, to about 0.865. The largest gain came from matrix factorization, which reached a final RMSE of `r round(RMSE(final_pred, final_holdout_test$rating), 4)` on the `final_holdout_test` set, about 27% lower than the naive model and about 10% lower than the best baseline model. Matrix factorization works well here because it captures patterns the baseline models cannot: groups of users who tend to like the same kinds of movies.
#' 
#' ## Limitations
#' 
#' - **Only users and movies are used in the final model.** Matrix factorization works on the user-by-movie ratings matrix, so the final model ignores time and genre. Our earlier results suggest this costs little due to insignificant RMSE-lowering effects from time and genre, but the information is not used.
#' - **New users and movies cannot be predicted well.** The model learns factors only for users and movies that appear in the training data. A brand-new user or movie with no ratings would need a different approach (the "cold start" problem).
#' - **Tuning used a single train/test split** for choosing the regularization amounts and the number of iterations, so the chosen values could vary somewhat with a different split.
#' - **Results can vary slightly between runs.** `recosystem` trains with multiple threads, which can make results differ in the fourth decimal place even with a fixed seed.
#' - **Computational cost.** Tuning matrix factorization on about 9 million ratings is slow, which limited how many settings could be tested.
#' 
#' ## Future Work
#' 
#' - **Combine the baseline and matrix factorization models** by fitting matrix
#' factorization on the residuals after the regularized movie and user effects.
#' - **Use models that can include extra information,** such as factorization machines (which can include genre) or timeSVD++ (which lets user and movie effects change over time).
#' - **Add new features,** such as a movie's release year (available in its title) or each user's preference for individual genres.
#' - **Tune more thoroughly,** using cross-validation for every setting
#' (including the number of iterations) and testing the learning rate more
#' widely.
