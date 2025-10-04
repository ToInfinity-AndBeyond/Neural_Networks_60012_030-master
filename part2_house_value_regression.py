import torch
import pickle
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
import matplotlib.pyplot as plt
import os
import copy
import argparse


class Regressor():
    """
    Neural Network Regressor for house price prediction.
    Implements a multi-layer perceptron with configurable architecture.
    """
    def rmse_loss(self, y_pred, y_true):
       #Calculates Root Mean Square Error between predictions and true values.
       return torch.sqrt(torch.mean((y_pred - y_true) ** 2))

    def __init__(self, x = None, nb_epoch = 500, batch_size = 64, 
                 lr = 0.0001, hidden_layers = 2, 
                 hidden_size = 32, activation_function = torch.nn.ReLU, 
                 input_size = 13):
        # You can add any input parameters you need
        # Remember to set them with a default value for LabTS tests
        """
        Initialize the neural network model.
        
        Args:
            x: Input data for determining network size
            nb_epoch: Number of training epochs
            batch_size: Size of training batches
            lr: Learning rate
            hidden_layers: Number of hidden layers
            hidden_size: Number of neurons in hidden layers
            activation_function: Activation function to use
            input_size: Size of input layer
        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        # Define expected columns for the dataset
        self.columns = [
            'longitude', 'latitude', 'housing_median_age', 'total_rooms', 
            'total_bedrooms', 'population', 'households', 'median_income', 
            'ocean_proximity_<1H OCEAN', 'ocean_proximity_INLAND', 'ocean_proximity_ISLAND', 
            'ocean_proximity_NEAR BAY', 'ocean_proximity_NEAR OCEAN'
            ]
        
        # Set network architecture parameters
        self.input_size = input_size if x is None else self._preprocessor(x, training=True)[0].shape[1]
        self.nb_epoch = nb_epoch 
        self.hidden_size = hidden_size
        self.hidden_layers = hidden_layers
        self.lr = lr
        self.activation_function = activation_function
        self.output_size = 1

        # Construct neural network layers 
        layers = [torch.nn.Linear(self.input_size, self.hidden_size), self.activation_function()]

        # Add hidden layers
        for _ in range(self.hidden_layers):
            layers.append(torch.nn.Linear(self.hidden_size, self.hidden_size))
            layers.append(self.activation_function())

        # Add output layer
        layers.append(torch.nn.Linear(self.hidden_size, self.output_size))

        self.model = torch.nn.Sequential(*layers)
        self.loss_function = self.rmse_loss
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.batch_size = batch_size

        return

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def _preprocessor(self, x, y=None, training=False):
        """ 
            Preprocess input of the network.
            
            Arguments:
                - x {pd.DataFrame} -- Raw input array of shape 
                    (batch_size, input_size).
                - y {pd.DataFrame} -- Raw target array of shape (batch_size, 1).
                - training {boolean} -- Boolean indicating if we are training or 
                    testing the model.

            Returns:
                - {torch.tensor} or {numpy.ndarray} -- Preprocessed input array of
                size (batch_size, input_size). The input_size does not have to be the same as the input_size for x above.
                - {torch.tensor} or {numpy.ndarray} -- Preprocessed target array of
                size (batch_size, 1).
        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        # Avoid modifying the original input
        x_processed = x.copy()
        y_processed = y.copy() if y is not None else None

        # One-hot encode categorical data
        categorical_col = 'ocean_proximity'
        if categorical_col in x_processed.columns:
            encoded_data = pd.get_dummies(x_processed[categorical_col], prefix=categorical_col)
            x_processed = pd.concat([x_processed.drop(columns=[categorical_col]), encoded_data], axis=1)

        # Training-specific preprocessing
        if training:
            # Capture column means for filling missing values
            self.mean_values = x_processed.mean()
            # Initialize scaler for numeric columns
            self.numeric_features = [col for col in x_processed.columns if not col.startswith('ocean_proximity')]
            self.scaler = MinMaxScaler().fit(x_processed[self.numeric_features])

        # Fill missing values and standardize numeric columns
        x_processed.fillna(self.mean_values, inplace=True)
        x_processed[self.numeric_features] = self.scaler.transform(x_processed[self.numeric_features])

        # Ensure column consistency
        x_processed = x_processed.reindex(columns=self.columns, fill_value=0).astype(float)

        # Convert data to PyTorch tensors
        x_tensor = torch.tensor(x_processed.values, dtype=torch.float32)
        y_tensor = torch.tensor(y_processed.values, dtype=torch.float32) if y_processed is not None else None

        return x_tensor, y_tensor
    
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def fit(self, x, y, validation_data=None, plot=False):
        """
        Train the model with early stopping.
        
        Args:
            x: Training features
            y: Training targets
            validation_data: Optional tuple of (x_val, y_val)
        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        # Split or assign training/validation data
        if validation_data:
            x_train, y_train = x, y
            x_val, y_val = validation_data
        else:
            x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, shuffle=True)

        # Preprocess training data
        preprocessed_train_data = self._preprocessor(x_train, y=y_train, training=True)
        X_train, Y_train = preprocessed_train_data

        # Initialize tracking variables
        self.train_losses = []
        self.validation_losses = []
        self.optimal_validation_loss = float('inf')
        best_model = None
        optimal_epoch_num = 0

        print(f"Training initiated with parameters: {self.get_params()}")

        # Start training loop
        for current_epoch_num in range(self.nb_epoch):
            self.model.train()

            # Mini-batch training
            batch_size = self.batch_size or len(X_train)
            for batch_start in range(0, len(X_train), batch_size):
                batch_end = batch_start + batch_size
                input_batch = X_train[batch_start:batch_end]
                target_batch = Y_train[batch_start:batch_end]

                # Perform forward pass and compute loss
                predictions = self.model(input_batch)
                loss = self.loss_function(predictions, target_batch)

                # Backward pass and optimization
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

            # Evaluate on training and validation datasets
            train_loss = self.score(x_train, y_train)
            validation_loss = self.score(x_val, y_val)

            # Log losses for analysis
            self.train_losses.append(train_loss)
            self.validation_losses.append(validation_loss)

            if plot:
                plot_losses(self.train_losses, self.validation_losses, live_plot=True)

            print(f"Epoch {current_epoch_num + 1}/{self.nb_epoch}: "
                f"Training RMSE = {train_loss:.4f}, Validation RMSE = {validation_loss:.4f}")

            # Update the best model state if validation improves
            if validation_loss < self.optimal_validation_loss:
                self.optimal_validation_loss = validation_loss
                optimal_epoch_num = current_epoch_num
                best_model = copy.deepcopy(self.model.state_dict())

            # Check for early stopping
            if (current_epoch_num - optimal_epoch_num) >= 30:
                print(f"Stopping early at epoch {current_epoch_num + 1}")
                break

        # Restore the best model state
        if best_model is not None:
            self.model.load_state_dict(best_model)

        if plot:
            plot_losses(self.train_losses, self.validation_losses, save_path='hyperparameter_tuning/losses_comparison.png')

        print(f"Training completed. Best validation RMSE: {self.optimal_validation_loss:.4f} at epoch {optimal_epoch_num + 1}")
        return self

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

            
    def predict(self, x):
        """
        Output the value corresponding to an input x.

        Arguments:
            x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).

        Returns:
            {np.ndarray} -- Predicted value for the given input (batch_size, 1).

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        preprocessed_inputs, _ = self._preprocessor(x, training=False)

        # Switch model to evaluation mode
        self.model.eval()

        # Forward pass and detach results
        with torch.no_grad():
            output_tensor = self.model(preprocessed_inputs)
            output_array = output_tensor.cpu().numpy() 

        return output_array

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def score(self, x, y):
        """
        Function to evaluate the model accuracy on a validation dataset.

        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw output array of shape (batch_size, 1).

        Returns:
            {float} -- Quantification of the efficiency of the model.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        _, processed_targets = self._preprocessor(x, y=y, training=False)

        # Generate predictions
        predictions = self.predict(x)
        # Convert predictions to tensor for loss calculation
        prediction_tensor = torch.tensor(predictions, dtype=torch.float32)
        # Compute and return the loss
        loss_value = self.loss_function(prediction_tensor, processed_targets)

        return loss_value.item()
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################
    def set_params(self, **parameters):
        """
        Set model parameters using keyword arguments.
        e.g., model.set_params(hidden_size=64, lr=0.001)
        """
        for key, value in parameters.items():
            setattr(self, key, value)
        return self

    def get_params(self, deep = True):
        """
        Return current model parameters as dictionary.
        deep: parameter for scikit-learn compatibility
        """
        return {
            'hidden_size': self.hidden_size,
            'hidden_layers': self.hidden_layers,
            'lr': self.lr,
            'batch_size': self.batch_size,
            'activation_function': self.activation_function
        }

def plot_losses(train_losses, validation_losses, live_plot=False, save_path=None):
    """
    Plot training and validation losses over epochs.
    
    Args:
        train_losses: List of training losses
        validation_losses: List of validation losses
        live_plot: Boolean to display plot interactively
        save_path: Path to save plot as image
    """
    if live_plot:
        plt.ion()
    else:
        plt.ioff()

    plt.clf()
    plt.figure(figsize=(10, 6))
    plt.xlabel('Training Epochs', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE Loss', fontsize=14, fontweight='bold')
    plt.title('Training and Validation Losses', fontsize=16, fontweight='bold')
    plt.plot(train_losses, label='Training Loss')
    plt.plot(validation_losses, label='Validation Loss')
    plt.legend()

    if save_path is not None:
        plt.savefig(save_path)
    
    if live_plot:
        plt.draw()
        plt.pause(0.001)
    else:
        plt.show()
        plt.close()


def save_regressor(trained_model): 
    """ 
    Utility function to save the trained regressor model in part2_model.pickle.
    """
    # If you alter this, make sure it works in tandem with load_regressor
    with open('part2_model.pickle', 'wb') as target:
        pickle.dump(trained_model, target)
    print("\nSaved model in part2_model.pickle\n")


def load_regressor(): 
    """ 
    Utility function to load the trained regressor model in part2_model.pickle.
    """
    # If you alter this, make sure it works in tandem with save_regressor
    with open('part2_model.pickle', 'rb') as target:
        trained_model = pickle.load(target)
    print("\nLoaded model in part2_model.pickle\n")
    return trained_model



def perform_hyperparameter_search(x_train, y_train):
    """
    Perform hyperparameter optimization using RandomizedSearchCV and fine-tuning.
    
    Args:
        x_train: Training features
        y_train: Training targets
        
    Returns:
        dict: Optimal hyperparameters
    """

    #######################################################################
    #                       ** START OF YOUR CODE **
    #######################################################################

    # Define search space for hyperparameters
    param_grid = {
        'hidden_size': [8, 16, 32, 64, 128],
        'hidden_layers': [1, 2, 3, 4, 5, 6],
        'lr': [0.01, 0.001, 0.0001, 0.00001],
        'batch_size': [32, 64, 128],
        'activation_function': [torch.nn.ReLU, torch.nn.Sigmoid, torch.nn.Tanh],
    }

    # Initial randomized search
    base_model = Regressor(x_train)
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        scoring='neg_mean_squared_error',
        cv=5,
        n_iter=10,
        n_jobs=-1,
        verbose=4,
    )
    random_search.fit(x_train, y_train)
    
    # Save initial results
    optimal_params = random_search.best_params_
    result_dir = "hyperparameter_tuning"
    os.makedirs(result_dir, exist_ok=True)

    # Fine-tuning parameters individually
    tuned_params = optimal_params.copy()
    for param, values in param_grid.items():
        best_value, lowest_loss = None, float('inf')
        losses_by_value = {}

        # Iterate through values for the current parameter
        for value in values:
            print(f"Tuning {param}: {value}")
            tuned_params[param] = value
            model = Regressor(x_train, **tuned_params)
            model.fit(x_train, y_train)
            losses_by_value[value] = model.validation_losses
            
            # Update best parameter if validation improves
            if model.optimal_validation_loss < lowest_loss:
                lowest_loss = model.optimal_validation_loss
                best_value = value

        # Log tuning results and update tuned_params
        tuned_params[param] = best_value
        # Plot validation loss for each parameter value
        # Plot validation loss for each parameter value
        plt.figure(figsize=(10, 6))

        # Shorten the labels for activation functions
        short_labels = {
            torch.nn.ReLU: "ReLU",
            torch.nn.Sigmoid: "Sigmoid",
            torch.nn.Tanh: "Tanh"
        }

        for value, losses in losses_by_value.items():
            label = f"{param}: {short_labels.get(value, str(value))}"  # Use short labels if available
            plt.plot(range(len(losses)), losses, label=label)

        plt.xlabel("Training Epochs", fontsize=14, fontweight='bold') 
        plt.ylabel("Validation Loss (RMSE)", fontsize=14, fontweight='bold')        
        plt.title(f"Impact of {param} on Validation Loss", fontsize=16, fontweight='bold')

        # Move the legend outside the plot
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()

        plt.savefig(f"{result_dir}/{param}_tuning.png", bbox_inches="tight")
        plt.close()



    # Save final tuned parameters
    print(f"Final optimized parameters: {tuned_params}")
    with open(os.path.join(result_dir, "best_parameters_result.txt"), "w") as file:
        file.write(str(tuned_params))
    
    return tuned_params

    #######################################################################
    #                       ** END OF YOUR CODE **
    #######################################################################


def example_main():
    parser = argparse.ArgumentParser(description='Train neural networks')
    parser.add_argument('--tune', action='store_true', help='Set this if you want to tune hyperparameters')
    parser.add_argument('--load', action='store_true', help='Load the saved model instead of training')
    parser.add_argument('--plot', action='store_true', help='Plot training and validation losses')
    args = parser.parse_args()

    output_label = "median_house_value"
    data = pd.read_csv("housing.csv")

    x = data.loc[:, data.columns != output_label]
    y = data.loc[:, [output_label]]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=True)
    
    if args.load:
        regressor = load_regressor()
    else: 
        if args.tune:
            # Perform hyperparameter tuning if --tune flag is set
            best_params = perform_hyperparameter_search(x_train, y_train)
            regressor = Regressor(x_train, **best_params)
            
            # Save both best parameters and test error in the same file
            result_dir = "hyperparameter_tuning"
            os.makedirs(result_dir, exist_ok=True)        
        else:
            # Use default parameters from __init__
            regressor = Regressor(x_train)
    
    # Train model
    regressor.fit(x_train, y_train, plot=args.plot)
    
    # Calculate test error
    error = regressor.score(x_test, y_test)
    print("\nRegressor error: {}\n".format(error))
    
    if args.tune:
        with open(os.path.join(result_dir, "best_params.txt"), "w") as f:
            f.write("Best Parameters:\n")
            f.write(str(best_params))
            f.write("\n\nTest Error (RMSE):\n")
            f.write(str(error))
    
    # Save the model
    save_regressor(regressor)

if __name__ == "__main__":
    example_main()