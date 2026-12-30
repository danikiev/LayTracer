.. _overview:

========
Overview
========

.. only:: html

   .. container:: laytracer-index-logo

      .. image:: _static/laytracer-logo-full.svg
         :alt: LayTracer logo
         :align: center
         :width: 520px

**LayTracer** is an open-source Python package for computing ray paths, travel times, and amplitude attributes in horizontally layered (1D) velocity models whose layers have a constant velocity or a velocity that changes linearly with depth. The layers can also all dip by one angle. It traces direct, turning, reflected, transmitted, converted, and head waves, and it returns first-arrival times without a grid. It is based on the dimensionless ray parameter method of :cite:t:`FangChen2019`, achieving rapid convergence.

**Current Version:** |release| (:ref:`changelog`)

.. only:: html
   
   **DOI:** |DOI| (:ref:`citing`)

   .. |DOI| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.18850919.svg
         :target: https://doi.org/10.5281/zenodo.18850919

.. only:: latex

   **This documentation online:** `danikiev.github.io/LayTracer <https://danikiev.github.io/LayTracer>`_

   **DOI:** `10.5281/zenodo.18850919 <https://doi.org/10.5281/zenodo.18850919>`__ (:ref:`citing`)

----

**Features:**

* Checked two-point solves using the dimensionless ray parameter
* Explicit prescribed reflected, transmitted, converted, multiple, and head-wave paths, also with conversion between P and SV along the head wave
* First arrivals as the earliest of the direct wave and all head waves, without a grid
* Layers with a linear velocity gradient, whose rays are circular arcs in closed form
* Turning waves, with all rays of a triplication and their KMAH indices
* Parallel dipping layers, with derivatives with respect to the dip and its azimuth
* Fluid layers, such as water, with the coefficients and the head waves at their boundaries
* Opt-in numerical diagnostics and sparse fixed-topology sensitivities
* Travel time, attenuation, and relative spreading/coefficient attributes
* Ray direction cosines and wavefront curvatures at the source and at the receiver
* Many rays in one NumPy calculation, and parallel computations via `Joblib <https://joblib.readthedocs.io/>`_
* Standalone `Matplotlib <https://matplotlib.org/>`_ / `Plotly <https://plotly.com/>`_ visualisation and an interactive ray explorer
* Comprehensive `Sphinx <https://www.sphinx-doc.org/>`_ documentation with extensive theory available at `danikiev.github.io/LayTracer <https://danikiev.github.io/LayTracer>`_

.. only:: html

   **Quick Links:**

   .. grid:: 1 2 2 2
      :gutter: 3
        
      .. grid-item-card::
         :link: getting_started
         :link-type: ref
         :link-alt: getting started
         
         .. card-header::

            :fas:`play;pst-color-primary` **Getting Started**

         Install LayTracer, set up dependencies, and prepare input files.

      .. grid-item-card:: 
         :link: methodology
         :link-type: ref
         :link-alt: methodology

         .. card-header::

            :fas:`book;pst-color-primary` **Methodology**

         Understand core algorithms for seismic ray tracing.

      .. grid-item-card:: 
         :link: examples
         :link-type: ref
         :link-alt: examples

         .. card-header::

            :fas:`lightbulb;pst-color-primary` **Examples**

         Explore practical use cases of LayTracer in action.

      .. grid-item-card:: 
         :link: api
         :link-type: ref
         :link-alt: api

         .. card-header::

            :fas:`code;pst-color-primary` **API Reference**

         Access detailed API documentation for all modules.

      .. grid-item-card::
         :link: citing
         :link-type: ref
         :link-alt: citing

         .. card-header::

            :fas:`quote-right;pst-color-primary` **Citing**

         Find citation information and BibTeX entries for referencing LayTracer in your research.

      .. grid-item-card::
         :link: contributing
         :link-type: ref
         :link-alt: contributing

         .. card-header::

            :fas:`code-pull-request;pst-color-primary` **Contributing**

         Report issues, propose changes and set up a development environment.

      .. grid-item-card::
         :link: changelog
         :link-type: ref
         :link-alt: changelog

         .. card-header::

            :fas:`clock-rotate-left;pst-color-primary` **Changelog**

         Review release notes and notable changes across versions.

      .. grid-item-card::
         :link: credits
         :link-type: ref
         :link-alt: credits

         .. card-header::

            :fas:`users;pst-color-primary` **Credits**

         Acknowledge authors, contributors and used libraries in the development of LayTracer.

   .. grid:: 1
      :gutter: 3

      .. grid-item-card::
         :link: _static/laytracer.pdf
         :link-alt: pdf

         .. card-header::

            :fas:`file-pdf;pst-color-primary` **Download as PDF**

         Download this documentation as a standalone :fas:`file-pdf` PDF file.

----

.. toctree::
   :maxdepth: 3
   :hidden:
   :caption: Contents

   self   
   getting_started
   methodology   
   examples/index
   comparisons/index
   api/index
   citing
   contributing
   changelog
   credits
