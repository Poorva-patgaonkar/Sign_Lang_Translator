import sys; sys.path.insert(0,'.')
from src.data.synthetic import BiomechanicalISLGenerator, STATIC_POSES
import numpy as np

gen = BiomechanicalISLGenerator()
rng = np.random.default_rng(42)
classes = list(STATIC_POSES.keys()) + ['hello','thank you','please','help','water','food',
                                        'yes','no','sorry','good','morning','name','doctor','school','where']
errors = []
for c in classes:
    seq = gen.generate_sequence(c, 'signer_1', rng=rng)
    if seq.shape != (30, 126):
        errors.append(f'{c}: bad shape {seq.shape}')
    if np.any(np.isnan(seq)):
        errors.append(f'{c}: contains NaN')

if errors:
    print('ERRORS:', errors)
else:
    print(f'All {len(classes)} classes generated correctly (30, 126) with no NaN.')

seqA = gen.generate_sequence('A', rng=rng)
seqH = gen.generate_sequence('hello', rng=rng)
print('Sample A std:', round(float(seqA.std()), 4))
print('Sample hello std:', round(float(seqH.std()), 4))
