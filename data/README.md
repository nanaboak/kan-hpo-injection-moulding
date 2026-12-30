# Data files

The data are not part of this repository. Put the twelve csv files in one folder and pass it with `--data-dir`, or put them in a folder `Data` next to `KAN_HPO.py`.

| Mould | File names |
|---|---|
| A (source) | `MDK_TrainingData.csv`, `Tensile_TrainingData.csv`, `Viscosity_TrainingData.csv` |
| B | `Mold_B_MDK_TrainingData.csv`, `Mold_B_Tensile_TrainingData.csv`, `Mold_B_Viscosity_TrainingData.csv` |
| C | `Mold_C_..._TrainingData.csv` (same pattern) |
| D | `Mold_D_..._TrainingData.csv` (same pattern) |

`Mold B_...` with a space instead of the underscore is also accepted, and so is `Mold_A_...` for mould A.

MDK is the gear diameter (measurement over pins, in mm), Tensile the tensile force at failure (N) and Viscosity the solution viscosity (cm³/g).

Each row is one moulded part. Columns used:

- `Value` - measured quality characteristic
- `CavityNumber` - cavity 1 to 4
- `ID_Zk` - shot (cycle) identifier, shared by the parts of one shot
- `DateTime_Zk` - time stamp of the shot, used for the time order on moulds B, C and D
- process values of the machine: the 29 signals in `RAW_PROCESS_FEATURES` in `KAN_HPO.py` (`ActTim...`, `ActVol...`, `ActPrs...`, `ActTmp...`, `ActFlw...`)
- cavity pressures `ActPrsCavity1Max` to `ActPrsCavity4Max` and `ActPrsCavity1SwitchOver` to `ActPrsCavity4SwitchOver`

Other columns are ignored.
