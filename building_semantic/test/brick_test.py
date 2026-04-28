import pandas as pd
from rdflib import Graph, Namespace, RDF, RDFS, Literal
from brickschema.namespaces import BRICK

# FIX 1: Add a trailing slash or hash to the Namespace
BLDG = Namespace("http://example.org") 
g = Graph()
g.bind('brick', BRICK)
g.bind('bldg', BLDG)

# FIX 2: Check if file exists or use the correct filename
try:
    df = pd.read_csv('example.csv')
except FileNotFoundError:
    print("Error: 'example.csv' not found. Make sure the file is in this folder.")
    exit()

for _, row in df.iterrows():
    # FIX 3: Strip whitespace and ensure string type to avoid lookup errors
    p_name = str(row['Point_Name']).strip()
    e_name = str(row['Equipment']).strip()
    b_class = str(row['Brick_Class']).strip()
    
    point = BLDG[p_name]
    equip = BLDG[e_name]
    
    g.add((point, RDF.type, BRICK[b_class]))
    g.add((point, RDFS.label, Literal(row['Description'])))
    g.add((equip, RDF.type, BRICK.Equipment))
    g.add((point, BRICK.isPointOf, equip))

g.serialize(destination='building_output.ttl', format='turtle')
print("Success! Generated building_output.ttl")

