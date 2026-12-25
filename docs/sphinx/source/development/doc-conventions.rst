Documentation conventions
=========================

.. admonition:: Scope of this page

   **Answers:** the language, structure and page-contract rules for Doxygen comments and Sphinx
   pages.
   **Not here:** the documentation build commands (see :doc:`reproducing-the-checks`).

Doxygen (English and Chinese)
-----------------------------

Public comments in ``include/`` and ``src/`` carry bilingual markers: every ``@brief``, ``@param``
and ``@return`` has an ``[en]`` line and a ``[zh]`` line, and files carry a ``/*!`` block with an
``@ingroup`` tag and ``@since``. Refusal codes are listed in ``@return`` with the condition behind
each code. The Doxygen build filters one language at a time and produces a leaf for each.

Sphinx (English)
----------------

The Sphinx site is English-only. Hand-written pages open with a page-scope admonition:

.. code-block:: rst

   .. admonition:: Scope of this page

      **Answers:** the question this page answers.
      **Not here:** what belongs on another page.

Generated pages (capability, evidence, gallery and performance) are produced by their scripts under
``.github/project/docs/`` and include the same scope block; edit the source data, not the page.
Use ``:doc:`` cross-references and never point a page at local development-workspace paths or built
Doxygen artifacts; evidence and development pages may cite repository-local reproduction files.

Page structure
--------------

A task guide answers one question, gives a copyable example, says where its numbers come from, and
states what it does not claim. Evidence pages publish the check that recomputes each number.
