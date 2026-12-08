import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
# La secuencia LTF de sustitucion avisa en cada llamada; en tests es esperado.
warnings.filterwarnings("ignore", message="EHT-LTF .*secuencia de sustitucion")
