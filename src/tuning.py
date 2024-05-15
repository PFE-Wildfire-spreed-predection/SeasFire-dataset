from kerastuner import RandomSearch
import pandas as pd
import tensorflow as tf


class HyperparameterTuner:
    def __init__(
        self,
        build_model_fn,
        train_dataset,
        val_dataset,
        max_trials=5,
        executions_per_trial=3,
        directory="model_tuning",
        project_name="model",
        objective="val_loss",
        epochs=100,
        steps_per_epoch=None,
        validation_steps=None,
    ):
        self.build_model_fn = build_model_fn
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.max_trials = max_trials
        self.executions_per_trial = executions_per_trial
        self.directory = directory
        self.project_name = project_name
        self.tuner = None
        self.objective = objective
        self.epochs = epochs
        self.steps_per_epochs = steps_per_epoch
        self.validation_steps = validation_steps

    def tune(self):
        self.tuner = RandomSearch(
            self.build_model_fn,
            objective=self.objective,
            max_trials=self.max_trials,
            executions_per_trial=self.executions_per_trial,
            directory=self.directory,
            project_name=self.project_name,
        )
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor=self.objective, patience=3
        )

        self.tuner.search(
            self.train_dataset,
            validation_data=self.val_dataset,
            epochs=self.epochs,
            steps_per_epoch=self.steps_per_epochs,
            validation_steps=self.validation_steps,
            callbacks=[early_stopping],
        )

    def save_results(self, filename: str):
        # get all the trials
        trials = self.tuner.oracle.get_best_trials(self.max_trials)
        # get the hyperparameters for each trial
        all_trials = []
        all_scores = []
        all_params = []
        for i, trial in enumerate(trials):
            # Get the model for this trial
            model = self.tuner.load_model(trial)

            # Save the model
            model.save(
                f"{self.directory}/{self.project_name}/trial_{i}/model_{i}.keras"
            )
            all_trials.append(i)
            all_params.append(trial.hyperparameters.values)
            scores = {}
            metrics = trial.metrics.metrics
            for metric_name, metric in metrics.items():
                scores[metric_name] = metric.get_last_value()
            all_scores.append(scores)

        # save the hyperparameters and scores in one dataframe
        # Convert lists of dictionaries to DataFrames

        df_scores = pd.DataFrame(all_scores)
        df_params = pd.DataFrame(all_params)

        # Concatenate DataFrames along column axis
        df = pd.concat([df_params, df_scores], axis=1)
        # set the all_trias as index
        df.index = all_trials

        # Save DataFrame to CSV
        df.to_csv(f"{self.directory}/{self.project_name}/{filename}.csv", index=False)
