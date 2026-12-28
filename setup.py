"""Install the same catalogs used by the source checkout and the Electron bundle."""

from setuptools import find_packages, setup

assets = {
    "wow_voice_remaker._data.recipes": "recipes",
    "wow_voice_remaker._data.fixtures.bakeoff_eval": "fixtures/bakeoff_eval",
}
setup(
    packages=[*find_packages(where="src"), *assets],
    package_dir={"": "src", **assets},
    include_package_data=False,
    package_data={
        "wow_voice_remaker._data.recipes": [
            "archetypes.json", "cookbook_presets.json", "models.json", "sample_pronunciations.json",
            "speech_cultures.json",
        ],
        "wow_voice_remaker._data.fixtures.bakeoff_eval": [
            "entity_watchlist.json", "eval_corpus.json",
        ],
    },
)
