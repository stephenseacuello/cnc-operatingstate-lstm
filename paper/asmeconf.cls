%% asmeconf.cls  --  Minimal shim for local compilation
%% Provides the asmeconf commands used in main.tex so that the paper
%% compiles to a reasonable approximation of the ASME conference format.
%% For final submission, compile on Overleaf where the full asmeconf
%% package is pre-installed.
%%
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{asmeconf}[2025/01/01 Minimal ASME Conference shim]

%% ---- options ---------------------------------------------------------------
\newif\if@balance  \@balancefalse
\newif\if@colorlinks \@colorlinksfalse
\DeclareOption{balance}{\@balancetrue}
\DeclareOption{colorlinks}{\@colorlinkstrue}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax

%% ---- base class ------------------------------------------------------------
\LoadClass[twocolumn,10pt]{article}

%% ---- geometry --------------------------------------------------------------
\RequirePackage[letterpaper,margin=1in,columnsep=0.33in]{geometry}

%% ---- fonts -----------------------------------------------------------------
\RequirePackage[T1]{fontenc}
%% Use Computer Modern if newtx not available
\IfFileExists{newtxtext.sty}{%
  \RequirePackage{newtxtext,newtxmath}%
}{%
  \RequirePackage{mathptmx}% Times fallback
}
\RequirePackage{textcomp}

%% ---- essential packages ----------------------------------------------------
\RequirePackage{graphicx}
\RequirePackage{xcolor}
\RequirePackage{caption}
\RequirePackage[hidelinks]{hyperref}
\RequirePackage{url}

%% ---- caption style (ASME: bold label, small) --------------------------------
\captionsetup{font=small,labelfont=bf,labelsep=period}

%% ---- section formatting (ASME: uppercase for section, bold) -----------------
\RequirePackage{titlesec}
\titleformat{\section}{\normalfont\bfseries\MakeUppercase}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalfont\bfseries}{\thesubsection}{0.5em}{}
\titleformat{\subsubsection}{\normalfont\itshape}{\thesubsubsection}{0.5em}{}

%% ---- header commands -------------------------------------------------------
\newcommand{\ConfName}[1]{\gdef\@confname{#1}}
\newcommand{\PaperNo}[1]{\gdef\@paperno{#1}}
\newcommand{\PaperTitle}[1]{\gdef\@papertitle{#1}}
\newcommand{\SetAuthors}[1]{\gdef\@setauthors{#1}}
\newcommand{\SetAffiliation}[2]{\gdef\@affiliation{#2}}
\newcommand{\CorrespondingAuthor}[1]{\par{\small\textit{#1}}}

\newcommand{\affil}[1]{}

%% defaults
\gdef\@confname{ASME Conference}
\gdef\@paperno{CONF-XXXXX}
\gdef\@papertitle{Paper Title}
\gdef\@setauthors{Author}
\gdef\@affiliation{Affiliation}

%% ---- title page -------------------------------------------------------------
\renewcommand{\maketitle}{%
  \twocolumn[%
    \vspace*{-12pt}%
    \begingroup\centering
      {\footnotesize\textsf{\@confname}\par}%
      \vspace{2pt}%
      {\footnotesize\textsf{\@paperno}\par}%
      \vspace{12pt}%
      {\Large\bfseries\@papertitle\par}%
      \vspace{8pt}%
      {\normalsize\@setauthors\par}%
      \vspace{2pt}%
      {\small\itshape\@affiliation\par}%
      \vspace{16pt}%
    \endgroup
  ]%
}

%% ---- abstract environment ---------------------------------------------------
\renewenvironment{abstract}{%
  \section*{Abstract}
  \itshape
}{\par\vspace{6pt}\noindent\rule{\columnwidth}{0.4pt}\par}

%% ---- nomenclature environment -----------------------------------------------
\newenvironment{nomenclature}{%
  \section*{Nomenclature}
  \begin{list}{}{%
    \setlength{\labelwidth}{3cm}%
    \setlength{\leftmargin}{3.2cm}%
    \setlength{\labelsep}{0.2cm}%
    \setlength{\parsep}{0pt}%
    \setlength{\itemsep}{2pt}%
  }%
}{%
  \end{list}%
}
\newcommand{\entry}[2]{\item[\textbf{#1}] #2}

%% ---- header/footer ----------------------------------------------------------
\RequirePackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyfoot[C]{\small\thepage}

\endinput
