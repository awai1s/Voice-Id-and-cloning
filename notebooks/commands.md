You **do not** need to create a new environment “for notebooks”. You should use the **same venv** you already made (`.venv_spkid`) and simply **register it as a Jupyter kernel** (so it appears in the Kernel picker). This is done by installing `ipykernel` inside the venv and then running `python -m ipykernel install --user --name ... --display-name ...`. [stackoverflow](https://stackoverflow.com/questions/67286728/installing-a-ipykernel-and-running-jupyter-notebook-inside-a-virtual-env-not-u)

## Option 1 (recommended): register `.venv_spkid` as a kernel
In PowerShell, from your project folder:

### 1) Activate the venv
```powershell
.\.venv_spkid\Scripts\Activate.ps1
```


### 2) Install Jupyter kernel support in that venv
```powershell
pip install ipykernel
```


### 3) Register it as a kernel (visible in Notebook/VS Code)
```powershell
python -m ipykernel install --user --name venv_spkid --display-name "Python (venv_spkid)"
```
This is the standard kernel install command. [ipython.readthedocs](https://ipython.readthedocs.io/en/stable/install/kernel_install.html)

### 4) Verify kernels
```powershell
jupyter kernelspec list
```


Now open your notebook and select **Python (venv_spkid)** as the kernel.

## Option 2: launch Jupyter from the venv (also fine)
After activating `.venv_spkid`:
```powershell
pip install notebook
jupyter notebook
```
Launching Jupyter from inside the venv typically makes it default to that environment’s interpreter. [stackoverflow](https://stackoverflow.com/questions/67286728/installing-a-ipykernel-and-running-jupyter-notebook-inside-a-virtual-env-not-u)

## Do the same later for `.venv_tts`
When you create `.venv_tts`, repeat the same steps but with a different kernel name:
```powershell
.\.venv_tts\Scripts\Activate.ps1
pip install ipykernel
python -m ipykernel install --user --name venv_tts --display-name "Python (venv_tts)"
```
