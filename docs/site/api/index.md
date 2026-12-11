# API reference

```{eval-rst}
.. automodule:: clmsynth
   :no-members:
```

## What the package exports

```{eval-rst}
.. autosummary::

   labeling.DatasetContext
   clm_errors.InfeasibleAllocationError
   clm_errors.MissingConfigKey
   labeling.build_context
   metrics.clustering_ari
   metrics.clustering_mcc
   metrics.clustering_mcc_pair
   labeling.generate_additional_labels
   clm_label_engine.generate_clm_labels
   load_config
   run_pipeline
```

`load_config` and `run_pipeline` are public from the package only:

```{eval-rst}
.. autofunction:: clmsynth.load_config

.. autofunction:: clmsynth.run_pipeline
```

## Modules

```{eval-rst}
.. autosummary::
   :toctree: generated

   metrics
   clm_label_engine
   config_validation
   spatial_placement
   clm_errors
   config_tree
   resolved_config
   labeling
   dataset_sources
   byoc_source
   __main__
```
