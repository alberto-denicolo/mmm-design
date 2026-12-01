# Configurations

One YAML file per experiment. Scripts read it with `mmm_design.meta.load_config`
and copy it verbatim into the `.meta.json` they write, so a result can always be
matched to the settings that produced it.
