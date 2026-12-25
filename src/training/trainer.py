"""XGBoost trainer with Optuna optimization."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_squared_error
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from importlib.metadata import version as package_version
import pickle
import json
import os
import logging
import platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.utils.path_display import display_path, sanitize_text


class XGBoostTrainer:
    def __init__(self, property_name, training_space, seed=2024, cv_folds=5, output_dir=None):
        self.property_name = property_name
        self.training_space = training_space
        self.seed = seed
        self.cv_folds = cv_folds
        self.backend_params = {"tree_method": "hist", "device": "cpu"}
        self.early_stopping_rounds = 100
        self.min_folds_before_pruning = 2
        self.median_pruner_params = {
            "n_startup_trials": 10,
            "n_warmup_steps": self.min_folds_before_pruning - 1,
            "interval_steps": 1,
            "n_min_trials": 1,
        }
        self.eps = 1e-10
        self.output_dir = output_dir

        # Setup logging
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            log_file = os.path.join(output_dir, f"{property_name}_training.log")

            self.logger = logging.getLogger(f"{property_name}_{id(self)}")
            self.logger.setLevel(logging.INFO)
            self.logger.propagate = False  # Prevent duplicate logging

            # Clear existing handlers
            self.logger.handlers.clear()

            # Add file handler
            file_handler = logging.FileHandler(log_file, mode='w')
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(file_handler)

            # Add console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(console_handler)
        else:
            self.logger = logging.getLogger(property_name)

        self._log_runtime_info()

    def _log_runtime_info(self):
        """Log a single-line summary of the fixed backend."""
        self.logger.info(f"Backend: cpu | XGBoost {xgb.__version__}")

    def _transform_y(self, y):
        """Transform target if needed."""
        if self.training_space == "log10":
            return np.log10(y + self.eps)
        return y

    def _inverse_transform(self, y_log):
        """Inverse transform predictions."""
        if self.training_space == "log10":
            return 10 ** y_log - self.eps
        return y_log

    def _report_fold_result(self, trial, fold_rmses):
        """Report original-scale running CV performance at fold boundaries."""
        if not fold_rmses:
            raise ValueError("At least one completed fold is required")

        completed_folds = len(fold_rmses)
        running_mean = float(np.mean(fold_rmses))
        trial.report(running_mean, step=completed_folds - 1)

        can_prune = (
            self.min_folds_before_pruning <= completed_folds < self.cv_folds
        )
        if can_prune and trial.should_prune():
            raise optuna.TrialPruned(
                f"Pruned after {completed_folds} folds with running mean "
                f"RMSE={running_mean:.6f}"
            )

        return running_mean

    def optimize_hyperparameters(self, X_train, y_train, n_trials=800):
        """Optuna HPO with 5-fold CV."""
        self.logger.info(f"Starting hyperparameter optimization with {n_trials} trials")
        self.logger.info(f"Training space: {self.training_space}, CV folds: {self.cv_folds}")

        y_t = self._transform_y(y_train)

        def objective(trial):
            params = {
                "objective": "reg:squarederror",
                "seed": self.seed,
                "verbosity": 0,
                **self.backend_params,
                "n_estimators": trial.suggest_int("n_estimators", 600, 2200),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            }

            skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
            strata = pd.qcut(y_t, q=5, labels=False, duplicates='drop')
            fold_rmses = []

            for fold_num, (train_idx, val_idx) in enumerate(skf.split(X_train, strata)):
                Xt, Xv = X_train.iloc[train_idx], X_train.iloc[val_idx]
                yt, yv = y_t.iloc[train_idx], y_t.iloc[val_idx]

                bst = xgb.train(
                    params, xgb.DMatrix(Xt, label=yt), num_boost_round=params["n_estimators"],
                    evals=[(xgb.DMatrix(Xv, label=yv), "validation")],
                    callbacks=[xgb.callback.EarlyStopping(
                        rounds=self.early_stopping_rounds,
                        metric_name="rmse",
                        save_best=True,
                    )],
                    verbose_eval=False
                )

                yp = self._inverse_transform(bst.predict(xgb.DMatrix(Xv), iteration_range=(0, bst.best_iteration + 1)))
                fold_rmses.append(np.sqrt(mean_squared_error(y_train.iloc[val_idx].values, yp)))
                self._report_fold_result(trial, fold_rmses)

            cv_score = np.mean(fold_rmses)
            self.logger.info(f"Trial {trial.number}: RMSE={cv_score:.6f}")

            return cv_score

        # Add callback to log all trials
        def logging_callback(study, trial):
            if trial.state == optuna.trial.TrialState.COMPLETE:
                self.logger.info(f"[I] Trial {trial.number} finished with value: {trial.value:.6e} and parameters: {trial.params}. Best is trial {study.best_trial.number} with value: {study.best_value:.6e}.")
            elif trial.state == optuna.trial.TrialState.PRUNED:
                self.logger.info(f"[I] Trial {trial.number} pruned.")

        optuna.logging.disable_default_handler()
        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=self.seed),
            pruner=MedianPruner(**self.median_pruner_params),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True, callbacks=[logging_callback])

        # Summary statistics
        pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

        self.logger.info(f"\nOptimization completed!")
        self.logger.info(f"Total trials: {len(study.trials)}, Complete: {len(complete)}, Pruned: {len(pruned)}")
        self.logger.info(f"Best RMSE: {study.best_value:.6f}")
        self.logger.info(f"Best parameters: {study.best_params}")

        return study.best_params, study.best_value, study

    def evaluate_cv_stability(self, X_train, y_train, best_params):
        """Evaluate cross-validation stability."""
        self.logger.info(f"\nEvaluating CV stability with {self.cv_folds} folds...")

        y_t = self._transform_y(y_train)
        params = {"objective": "reg:squarederror", "seed": self.seed,
                  "verbosity": 0, **self.backend_params, **best_params}
        n_est = params.pop("n_estimators", 2000)

        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        strata = pd.qcut(y_t, q=5, labels=False, duplicates='drop')

        fold_rmses = []
        fold_r2s = []
        for fold_num, (train_idx, val_idx) in enumerate(skf.split(X_train, strata)):
            Xt, Xv = X_train.iloc[train_idx], X_train.iloc[val_idx]
            yt, yv = y_t.iloc[train_idx], y_t.iloc[val_idx]

            model = xgb.train(params, xgb.DMatrix(Xt, label=yt), num_boost_round=n_est,
                              evals=[(xgb.DMatrix(Xv, label=yv), "val")],
                              callbacks=[xgb.callback.EarlyStopping(
                                  rounds=self.early_stopping_rounds,
                                  metric_name="rmse",
                                  save_best=True,
                              )],
                              verbose_eval=False)

            yp = self._inverse_transform(
                model.predict(xgb.DMatrix(Xv), iteration_range=(0, model.best_iteration + 1))
            )
            y_true = y_train.iloc[val_idx].values
            rmse = np.sqrt(mean_squared_error(y_true, yp))
            r2 = 1 - np.sum((y_true - yp)**2) / np.sum((y_true - y_true.mean())**2)
            fold_rmses.append(rmse)
            fold_r2s.append(r2)

            # Log to both console and file
            msg = f"  Fold {fold_num + 1}: RMSE = {rmse:.6f}, R2 = {r2:.4f}"
            print(msg)  # Console
            self.logger.info(msg)  # File

        mean_rmse = np.mean(fold_rmses)
        std_rmse = np.std(fold_rmses)
        mean_r2 = np.mean(fold_r2s)
        std_r2 = np.std(fold_r2s)
        cv_coef = std_rmse / mean_rmse if mean_rmse > 0 else 0

        self.logger.info(f"\nCV Stability Results:")
        self.logger.info(f"  Mean RMSE: {mean_rmse:.6f}")
        self.logger.info(f"  Std RMSE: {std_rmse:.6f}")
        self.logger.info(f"  Mean R2: {mean_r2:.4f}")
        self.logger.info(f"  Std R2: {std_r2:.4f}")
        self.logger.info(f"  CV Coefficient: {cv_coef:.4f}")

        return {
            "rmse_mean": mean_rmse,
            "rmse_std": std_rmse,
            "r2_mean": mean_r2,
            "r2_std": std_r2,
            "cv_coef": cv_coef,
            "fold_rmses": [float(value) for value in fold_rmses],
            "fold_r2s": [float(value) for value in fold_r2s],
        }

    def train_final_model(self, X_train, y_train, best_params):
        """Train final model with early stopping."""
        from sklearn.model_selection import train_test_split

        y_t = self._transform_y(y_train)
        params = {"objective": "reg:squarederror", "seed": self.seed,
                  "verbosity": 0, **self.backend_params, **best_params}
        n_est = params.pop("n_estimators", 2000)

        # Sub-validation for early stopping
        Xs, Xv, ys, yv = train_test_split(X_train, y_t, test_size=0.2, random_state=self.seed)
        evals_result = {}
        tmp = xgb.train(params, xgb.DMatrix(Xs, label=ys), num_boost_round=n_est,
                        evals=[(xgb.DMatrix(Xv, label=yv), "validation")],
                        evals_result=evals_result,
                        early_stopping_rounds=self.early_stopping_rounds,
                        verbose_eval=False)
        best_iter = tmp.best_iteration

        # Final training on full data
        final = xgb.train(params, xgb.DMatrix(X_train, label=y_t),
                          num_boost_round=best_iter + 1, verbose_eval=False)
        final.set_attr(best_iteration=str(best_iter))

        return final, evals_result

    def evaluate_model(self, model, X_train, y_train, X_test, y_test):
        """Evaluate model on both train and test sets."""
        from sklearn.metrics import mean_absolute_error, r2_score

        # Train set evaluation
        y_train_t = self._transform_y(y_train)
        y_train_pred_t = model.predict(xgb.DMatrix(X_train))
        y_train_pred = self._inverse_transform(y_train_pred_t)

        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        train_mape = np.mean(np.abs((y_train - y_train_pred) / y_train)) * 100

        # Test set evaluation
        y_test_t = self._transform_y(y_test)
        y_test_pred_t = model.predict(xgb.DMatrix(X_test))
        y_test_pred = self._inverse_transform(y_test_pred_t)

        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        test_mape = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100

        metrics = {
            "train_rmse": train_rmse, "train_mae": train_mae, "train_r2": train_r2, "train_mape": train_mape,
            "test_rmse": test_rmse, "test_mae": test_mae, "test_r2": test_r2, "test_mape": test_mape,
        }

        if self.training_space == "log10":
            metrics.update({
                "train_rmse_log10": np.sqrt(mean_squared_error(y_train_t, y_train_pred_t)),
                "train_mae_log10": mean_absolute_error(y_train_t, y_train_pred_t),
                "train_r2_log10": r2_score(y_train_t, y_train_pred_t),
                "test_rmse_log10": np.sqrt(mean_squared_error(y_test_t, y_test_pred_t)),
                "test_mae_log10": mean_absolute_error(y_test_t, y_test_pred_t),
                "test_r2_log10": r2_score(y_test_t, y_test_pred_t),
            })

        self.logger.info(f"\nTrain Set Evaluation:")
        self.logger.info(f"RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}, R2: {train_r2:.6f}, MAPE: {train_mape:.2f}%")
        self.logger.info(f"\nTest Set Evaluation:")
        self.logger.info(f"RMSE: {test_rmse:.6f}, MAE: {test_mae:.6f}, R2: {test_r2:.6f}, MAPE: {test_mape:.2f}%")
        if self.training_space == "log10":
            self.logger.info(
                "Log10-space Test Evaluation: "
                f"RMSE: {metrics['test_rmse_log10']:.6f}, "
                f"MAE: {metrics['test_mae_log10']:.6f}, "
                f"R2: {metrics['test_r2_log10']:.6f}"
            )

        metrics["predictions"] = y_test_pred.tolist()
        return metrics

    def save_model(
        self,
        model,
        study,
        output_dir,
        test_metrics=None,
        evals_result=None,
        cv_stability=None,
        input_hashes=None,
    ):
        """Save model and training results."""
        os.makedirs(output_dir, exist_ok=True)
        model.save_model(os.path.join(output_dir, f"{self.property_name}_model.json"))
        with open(os.path.join(output_dir, "optuna_study.pkl"), "wb") as f:
            pickle.dump(study, f)

        results = {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "n_trials": len(study.trials),
            "reproducibility": {
                "seed": self.seed,
                "cv_folds": self.cv_folds,
                "early_stopping_rounds": self.early_stopping_rounds,
                "training_space": self.training_space,
                "backend": dict(self.backend_params),
                "sampler": {
                    "method": "optuna.samplers.TPESampler",
                    "seed": self.seed,
                },
                "pruning": {
                    "method": "optuna.pruners.MedianPruner",
                    "direction": "minimize",
                    "reported_value": "cumulative_mean_rmse_by_completed_fold",
                    "metric_space": "original",
                    "step_semantics": "zero_based_completed_fold_index",
                    "comparison_semantics": (
                        "best_intermediate_value_so_far_vs_completed_trial_median_at_current_step"
                    ),
                    "minimum_completed_folds": self.min_folds_before_pruning,
                    "pruning_check_completed_folds": list(
                        range(self.min_folds_before_pruning, self.cv_folds)
                    ),
                    "parameters": dict(self.median_pruner_params),
                },
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit-learn": package_version("scikit-learn"),
                    "xgboost": xgb.__version__,
                    "optuna": optuna.__version__,
                    "shap": package_version("shap"),
                    "shapiq": package_version("shapiq"),
                },
                "input_sha256": dict(input_hashes or {}),
            },
        }
        if test_metrics:
            results["test_metrics"] = {k: v for k, v in test_metrics.items() if k != "predictions"}
        if cv_stability:
            results["cv_stability"] = cv_stability
        with open(os.path.join(output_dir, "training_results.json"), "w") as f:
            json.dump(results, f, indent=2)

        if test_metrics and "predictions" in test_metrics:
            pd.DataFrame({"predictions": test_metrics["predictions"]}).to_csv(
                os.path.join(output_dir, "test_predictions.csv"), index=False)

        if evals_result:
            with open(os.path.join(output_dir, "evals_result.pkl"), "wb") as f:
                pickle.dump(evals_result, f)

        self.logger.info(f"\nModel and results saved to {display_path(output_dir)}")
        self._generate_optuna_plots(study, output_dir)

        return evals_result

    def _generate_optuna_plots(self, study, output_dir):
        """Generate Optuna visualization plots."""
        # Move optuna_plots to plots directory
        plot_dir = os.path.join(output_dir, "..", "plots", "optuna")
        plot_dir = os.path.abspath(plot_dir)
        os.makedirs(plot_dir, exist_ok=True)

        plt.rcParams['font.family'] = 'Arial'

        try:
            # Optimization history
            fig = optuna.visualization.matplotlib.plot_optimization_history(study)
            plt.savefig(os.path.join(plot_dir, "optimization_history.jpg"), dpi=150, bbox_inches='tight')
            plt.close()

            # Parameter importance
            fig = optuna.visualization.matplotlib.plot_param_importances(study)
            plt.savefig(os.path.join(plot_dir, "param_importances.jpg"), dpi=150, bbox_inches='tight')
            plt.close()

            self.logger.info(f"Optuna plots saved to {display_path(plot_dir)}")
        except Exception as e:
            self.logger.warning(f"Failed to generate Optuna plots: {sanitize_text(e)}")
