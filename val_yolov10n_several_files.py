import yaml
import subprocess


def change_yaml_file(yaml_file_path, new_train_directory):
    # Load the existing YAML file
    with open(yaml_file_path, 'r') as file:
        config = yaml.safe_load(file)

    # Update the 'train' directory path
    config['val'] = new_train_directory

    # Save the updated YAML file
    with open(yaml_file_path, 'w') as file:
        yaml.safe_dump(config, file)


def main():
    yaml_file = './data/coastal_data_2025_01_14.yaml'  # Path to your YAML file
    python_script = './val_yolov10n.py'  # Path to your Python script
    folders = [
        '/path/to/your/datasets/Height_Comparison/20m/PHASPP_SUR/20240901 (3)/images',
        '/path/to/your/datasets/Height_Comparison/30m/PHASPP_SUR/20240901 (4)/images',
        '/path/to/your/datasets/Height_Comparison/40m/PHASPP_SUR/20240901 (5)/images',
        '/path/to/your/datasets/Height_Comparison/50m/PHASPP_SUR/20240901 (6)/images',
        '/path/to/your/datasets/Height_Comparison/60m/PHASPP_SUR/20240901 (7)/images'
    ]

    for folder in folders:
        print(f"Updating YAML file with folder: {folder}")
        change_yaml_file(yaml_file, folder)

        # Run the Python script
        print(f"Running {python_script}...")
        result = subprocess.run(['python', python_script], capture_output=True, text=True)

        # Check the result
        if result.returncode == 0:
            print(f"Script completed successfully for {folder}\nOutput:\n{result.stdout}")
        else:
            print(f"Error running script for {folder}\nError:\n{result.stderr}")


if __name__ == '__main__':
    main()
