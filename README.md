Use Zenodo DOI to access data for training/validating the CNN-LSTM models.

Zenodo DOI: 10.5281/zenodo.18759539

Download the 'Splitter.zip' file.

Extract the contents from the .zip file.

The .ipynb Python scripts in this GitHub repository must be ran in the same directory as the Splitter directory in order to run.

-------------------------------------------------------------------------------------------------------------------------------------

The .py files require NVIDIA Modulus to run. It is recommended to install NVIDIA Modulus using Docker. 

The .py files require a configuration file (ends with .yaml) in order to assign the number of points to the boundary and interior 
constraints of the PINN. The configuration file must be contained within the conf directory: "conf/config.yaml" for example.

The configuration file may need changing depending on what .py script is being run. 
