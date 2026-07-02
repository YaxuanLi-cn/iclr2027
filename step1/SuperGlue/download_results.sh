#!/bin/bash

hf download --repo-type dataset YaxuanLi/UAVM_Baseline_SuperGlue_Output --local-dir .

unzip matches_data.zip -d ../

rm -rf matches_data.zip


