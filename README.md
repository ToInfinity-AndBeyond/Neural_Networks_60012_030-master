1. Go to Neural_Networks_60012_030 directory. 

2. Type 

   `python3 part2_house_value_regression.py` for training the model with default parameters 

   `python3 part2_house_value_regression.py --tune` for hyperparameter tuning 

   `python3 part2_house_value_regression.py --load`
   to load the model with the best hyperparameters

   and press return. 
   

3. The model will be trained on the train dataset and will be saved as part2_model.pickle in the current directory, and the test error (RMSE) will be displayed in the terminal. 


4. The ––load flag is used to load the best model stored at ‘part2_model.pickle’. Use `--plot` flag together to generate a graph of training loss and validaton loss for the best model. Find the image in hyper


5. The ––tune flag is used to perform hyperparameter tuning. A regressor model will be created with the best hyperparameters found. Use `--plot` flag to plot the validation loss for each hyperparameter. A folder named hyperparameter_tuning will be created, containing validation loss plots for each hyperparameter (e.g., hidden_size_tuning.png, lr_tuning.png), as well as a file best_parameters_result.txt which includes the best hyperparameters and the test error (RMSE). 
