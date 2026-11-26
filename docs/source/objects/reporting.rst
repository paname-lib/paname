..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense
   
Reporting
=========

PANAME turns attack outputs into result objects, metrics, and reports. MIA
and reconstruction reports are Markdown files accompanied by figures. The CLI
generates these reports when running the corresponding techniques; see
:doc:`../quickstart`.

Reports are available in English and French. They include experiment metadata
and a disclaimer as well as metrics and figures. A report is an aid to
technical assessment, not a conclusion by itself.

Membership inference results
----------------------------

``MIAResult`` takes membership labels and attack scores in the same sample
order. It computes the area under the ROC curve (AUC) and, by default, true
positive rates at false positive rates of 1% and 0.01%. Higher scores indicate
stronger evidence of membership.

Measuring a true positive rate at a given false positive rate requires enough
non-members: at least ``1 / FPR`` to measure it and ``10 / FPR`` as a
recommended minimum for a more reliable estimate. When it cannot be measured,
the metric is reported as unavailable. Both members and non-members are
required to evaluate these metrics.

.. autoclass:: paname.metrics.mia.MIAResult
   :members: to_csv, to_json
   :inherited-members:
   :no-index:

Generating a membership inference report
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following example uses illustrative labels and scores, not an actual
audit. Replace them with verified membership labels and aligned attack scores
to assess a model.

.. code-block:: python

   from paname.metrics.mia import MIAResult
   from paname.reporting.report import generate_mia_report

   result = MIAResult(
       membership=[True, False, True, False],
       mia_scores=[0.8, 0.2, 0.6, 0.1],
   )
   report_path = generate_mia_report(
       {"LossMIA": result},
       output_dir="reports",
       language="en",
   )
   print(report_path)

The example has too few non-members for the default low-FPR metrics. The
report includes the available metrics, ROC curves, and score distributions.
Pass multiple named ``MIAResult`` objects to compare attacks.

.. autofunction:: paname.reporting.report.generate_mia_report
   :no-index:

Reconstruction results
----------------------

``ReconstructionResult`` compares generated candidates to target samples
using a user-provided distance function and threshold. It computes precision,
count, and other information for examining the results. When both datasets
contain auxiliary knowledge ``k``, it also supports targeted evaluation and
per-``k`` results. See :doc:`extraction_techniques` for the candidate
generation and scoring interface.

.. autoclass:: paname.metrics.reconstruction.ReconstructionResult
   :members: to_csv, to_json
   :inherited-members:
   :no-index:

Generating a reconstruction report
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass one or more named ``ReconstructionResult`` objects to
``generate_reconstruction_report``. The report includes metrics, figures,
and representative candidate/target pairs; targeted reports can also include
per-``k`` summaries.

.. autofunction:: paname.reporting.report.generate_reconstruction_report
   :no-index:


Displaying a report in a notebook
---------------------------------

.. autofunction:: paname.reporting.report.display_report_in_notebook
   :no-index:

Discoverable extraction
-----------------------

``DiscoverableExtraction`` returns a ``DiscoverableExtractionResult`` with
the extraction rate and evaluated examples. Its Wikipedia use case produces
a graph rather than the Markdown reports described above.

.. autoclass:: paname.extraction_techniques.discoverable_extraction.evaluation.DiscoverableExtractionResult
   :no-members:
   :no-index: