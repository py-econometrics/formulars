mod rank;

use std::collections::BTreeSet;

use polars::prelude::PlSmallStr;
use serde::{Deserialize, Serialize};

use crate::formula::{ColumnMetadata, ComponentKey, Factor, FittedTerm, FixedEffect};
use crate::selection::rank::{Absorbed, Function, greedy_basis, relations};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColumnSelection {
    /// Every candidate column
    All,
    /// Selection of linearly independent columns
    FullRank,
}

impl ColumnSelection {
    pub(crate) fn select(
        &self,
        terms: Vec<FittedTerm>,
        fixed_effects: &[FixedEffect],
    ) -> Vec<FittedTerm> {
        match self {
            Self::All => terms,
            Self::FullRank => {
                let kept = full_rank(&terms, fixed_effects);
                let terms = terms.into_iter();
                terms.map(|term| term.select_columns(&kept)).collect()
            }
        }
    }
}

fn full_rank(terms: &[FittedTerm], fixed_effects: &[FixedEffect]) -> BTreeSet<PlSmallStr> {
    let mut variables = Variables::default();
    let relations = terms
        .iter()
        .flat_map(|term| {
            let columns = term.all_columns().iter();
            let functions = columns.map(|metadata| variables.function(metadata));
            relations(&functions.collect::<Vec<_>>())
        })
        .collect::<Vec<_>>();
    let mut candidates = terms
        .iter()
        .flat_map(FittedTerm::selected_columns)
        .enumerate()
        .map(|(position, (term, metadata))| {
            let priority = (
                term.factors().len(),
                term.render(),
                reference_levels(metadata),
                position,
            );
            (priority, &metadata.name, variables.function(metadata))
        })
        .collect::<Vec<_>>();
    candidates.sort_unstable_by(|(left, ..), (right, ..)| left.cmp(right));
    let absorbed = fixed_effects
        .iter()
        .map(|effect| variables.absorbed(effect))
        .collect::<Vec<_>>();
    let (names, functions): (Vec<_>, Vec<_>) = candidates
        .into_iter()
        .map(|(_, name, function)| (name, function))
        .unzip();
    greedy_basis(&functions, &relations, &absorbed)
        .into_iter()
        .map(|index| names[index].clone())
        .collect()
}

/// The number of factors for which the column holds the reference level
fn reference_levels(metadata: &ColumnMetadata) -> usize {
    let contributions = metadata.contributions().iter();
    contributions
        .filter(|contribution| {
            let categorical = contribution.factor().as_categorical();
            categorical.is_some_and(|(_, state)| contribution.levels().contains(&state.reference()))
        })
        .count()
}

#[derive(Default)]
struct Variables<'a> {
    categorical: Vec<&'a Factor>,
    opaque: Vec<(&'a Factor, &'a ComponentKey)>,
}

impl<'a> Variables<'a> {
    fn function(&mut self, metadata: &'a ColumnMetadata) -> Function {
        let mut function = Function::one();
        for contribution in metadata.contributions() {
            let (factor, key) = (contribution.factor(), contribution.key());
            let factor_function = match factor.as_categorical() {
                Some((input, _)) => {
                    let variable = position(&mut self.categorical, input, |other| *other == input);
                    Function::levels(variable, contribution.levels())
                }
                None => Function::unknown(position(&mut self.opaque, (factor, key), |opaque| {
                    *opaque == (factor, key)
                })),
            };
            function = &function * &factor_function;
        }
        function
    }

    /// The generators that `effect` absorbs
    fn absorbed(&self, effect: &FixedEffect) -> Absorbed {
        Absorbed {
            variables: positions(&self.categorical, |variable| {
                variable.is_determined_by(effect.group)
            }),
            unknowns: positions(&self.opaque, |(factor, _)| {
                factor.is_determined_by(effect.group)
            }),
            intercept: effect.intercept,
            loadings: positions(&self.opaque, |(factor, _)| {
                effect
                    .loadings
                    .iter()
                    .any(|loading| loading.as_ref() == *factor)
            }),
        }
    }
}

/// The positions of the items in `items` for which `predicate` is true
fn positions<T>(items: &[T], predicate: impl Fn(&T) -> bool) -> BTreeSet<usize> {
    items
        .iter()
        .enumerate()
        .filter(|(_, item)| predicate(item))
        .map(|(position, _)| position)
        .collect()
}

fn position<T>(items: &mut Vec<T>, item: T, predicate: impl Fn(&T) -> bool) -> usize {
    items.iter().position(predicate).unwrap_or_else(|| {
        items.push(item);
        items.len() - 1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuiltFormula, Role};

    fn fit(source: &str, selection: ColumnSelection) -> BuiltFormula {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "a" => ["p", "p", "q", "q", "r", "r"],
            "b" => ["u", "v", "u", "v", "u", "v"],
            "x" => [1.0, 4.0, 2.0, 8.0, 5.0, 7.0],
            "t" => [1, 2, 3, 1, 2, 3],
        );
        let models = crate::parse(source).unwrap();
        let models = models.fit(&data.unwrap(), selection).unwrap();
        models.iter().next().unwrap().clone()
    }

    fn columns(model: &BuiltFormula, role: Role) -> Vec<String> {
        let columns = model.fitted().columns(role).unwrap();
        columns.map(|column| column.name().to_string()).collect()
    }

    fn full_rank(source: &str) -> Vec<String> {
        columns(&fit(source, ColumnSelection::FullRank), Role::Independent)
    }

    #[test]
    fn all_keeps_every_column() {
        let model = fit("y ~ C(a) | a", ColumnSelection::All);
        assert_eq!(
            columns(&model, Role::Independent),
            ["C(a)[`p`]", "C(a)[`q`]", "C(a)[`r`]"]
        );
    }

    #[test]
    fn no_level_is_redundant_without_an_intercept() {
        assert_eq!(
            full_rank("y ~ C(a) - 1"),
            ["C(a)[`p`]", "C(a)[`q`]", "C(a)[`r`]"]
        );
    }

    #[test]
    fn main_effects_are_kept_before_their_interaction() {
        assert_eq!(
            full_rank("y ~ C(a):C(b) + C(a) + C(b)"),
            [
                "1",
                "C(a)[`q`]:C(b)[`v`]",
                "C(a)[`r`]:C(b)[`v`]",
                "C(a)[`q`]",
                "C(a)[`r`]",
                "C(b)[`v`]"
            ],
        );
    }

    #[test]
    fn the_redundant_level_is_the_reference() {
        for (source, expected) in [
            (
                "y ~ C(a, ref='q')",
                &["1", "C(a, ref='q')[`p`]", "C(a, ref='q')[`r`]"][..],
            ),
            (
                "y ~ C(a, bin={'pq': ['p', 'q']}, ref='pq')",
                &["1", "C(a, bin={'pq': ['p', 'q']}, ref='pq')[`r`]"],
            ),
            (
                "y ~ C(a, ref='q')*C(b, ref='v')",
                &[
                    "1",
                    "C(a, ref='q')[`p`]",
                    "C(a, ref='q')[`r`]",
                    "C(b, ref='v')[`u`]",
                    "C(a, ref='q')[`p`]:C(b, ref='v')[`u`]",
                    "C(a, ref='q')[`r`]:C(b, ref='v')[`u`]",
                ],
            ),
            (
                "y ~ C(a):C(b)",
                &[
                    "1",
                    "C(a)[`p`]:C(b)[`v`]",
                    "C(a)[`q`]:C(b)[`u`]",
                    "C(a)[`q`]:C(b)[`v`]",
                    "C(a)[`r`]:C(b)[`u`]",
                    "C(a)[`r`]:C(b)[`v`]",
                ],
            ),
            // Each term drops its own reference
            (
                "y ~ C(a) + x + x:C(a, ref='r') - 1",
                &[
                    "C(a)[`p`]",
                    "C(a)[`q`]",
                    "C(a)[`r`]",
                    "x",
                    "C(a, ref='r')[`p`]:x",
                    "C(a, ref='r')[`q`]:x",
                ],
            ),
        ] {
            assert_eq!(full_rank(source), expected, "{source}");
        }
    }

    #[test]
    fn encodings_of_one_column_are_not_independent() {
        for (source, expected) in [
            (
                "y ~ C(a, ref='q') + C(a, ref='p')",
                ["1", "C(a, ref='p')[`q`]", "C(a, ref='p')[`r`]"],
            ),
            (
                "y ~ C(a, ref='p') + C(a, ref='q') - 1",
                [
                    "C(a, ref='p')[`p`]",
                    "C(a, ref='p')[`q`]",
                    "C(a, ref='p')[`r`]",
                ],
            ),
            (
                "y ~ C(a, bin={'pq': ['p', 'q']}) + C(a, ref='r')",
                [
                    "1",
                    "C(a, bin={'pq': ['p', 'q']})[`r`]",
                    "C(a, ref='r')[`p`]",
                ],
            ),
            (
                "y ~ C(a, keep='p') + C(a, keep=['p', 'q'])",
                ["1", "C(a, keep='p')[`p`]", "C(a, keep=['p', 'q'])[`q`]"],
            ),
            (
                "y ~ C(a):C(a, bin={'qr': ['q', 'r']})",
                [
                    "1",
                    "C(a)[`q`]:C(a, bin={'qr': ['q', 'r']})[`qr`]",
                    "C(a)[`r`]:C(a, bin={'qr': ['q', 'r']})[`qr`]",
                ],
            ),
        ] {
            assert_eq!(full_rank(source), expected, "{source}");
        }
    }

    #[test]
    fn columns_are_independent_in_the_observed_combinations() {
        // `s` and `w` are only observed together, so their columns are equal
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "a" => ["p", "p", "q", "q", "r", "r", "s", "s"],
            "b" => ["u", "v", "u", "v", "u", "u", "w", "w"],
        )
        .unwrap();
        let main_effects_first = [
            "1",
            "C(a)[`q`]",
            "C(a)[`r`]",
            "C(a)[`s`]",
            "C(b)[`v`]",
            "C(a)[`q`]:C(b)[`v`]",
        ];
        for (source, expected) in [
            ("y ~ C(a)*C(b)", &main_effects_first[..]),
            // The bin is observed with `v`, but `r` still isn't
            (
                "y ~ C(a)*C(b) + C(a, bin={'pr': ['p', 'r']}):C(b)",
                &main_effects_first,
            ),
            // The omitted level is observed, too
            (
                "y ~ C(a, omit='p')*C(b) - 1",
                &[
                    "C(a, omit='p')[`q`]",
                    "C(a, omit='p')[`r`]",
                    "C(a, omit='p')[`s`]",
                    "C(b)[`u`]",
                    "C(b)[`v`]",
                    "C(a, omit='p')[`q`]:C(b)[`v`]",
                ],
            ),
            ("y ~ C(a):C(b) | a + b", &["C(a)[`q`]:C(b)[`v`]"]),
        ] {
            let models = crate::parse(source).unwrap();
            let models = models.fit(&data, ColumnSelection::FullRank).unwrap();
            let model = models.iter().next().unwrap();
            assert_eq!(columns(model, Role::Independent), expected, "{source}");
        }
    }

    #[test]
    fn numeric_columns_are_independent() {
        assert_eq!(
            full_rank("y ~ x + t + poly(x, 2)"),
            [
                "1",
                "x",
                "t",
                "poly(x, degree=2, raw=false)[1]",
                "poly(x, degree=2, raw=false)[2]"
            ]
        );
    }

    #[test]
    fn a_fixed_effect_absorbs_functions_of_its_group() {
        for source in [
            "y ~ C(a) | a",
            "y ~ C(a, bin={'pq': ['p', 'q']}) | a",
            "y ~ C(a)*C(b) | a:b",
            "y ~ t + C(t) | t",
            "y ~ C(a):log(t) + poly(t, 2) + C(mul(t, 2)) | a:t",
            "y ~ mul(x, t) | x:t",
        ] {
            assert!(full_rank(source).is_empty(), "{source}");
        }
    }

    #[test]
    fn a_fixed_effect_absorbs_the_constant() {
        assert_eq!(full_rank("y ~ C(a) - 1 | b"), ["C(a)[`q`]", "C(a)[`r`]"]);
    }

    #[test]
    fn a_fixed_effect_absorbs_only_functions_of_its_group() {
        for (source, expected) in [
            (
                "y ~ C(a):C(b) | a + b",
                &["C(a)[`q`]:C(b)[`v`]", "C(a)[`r`]:C(b)[`v`]"][..],
            ),
            ("y ~ C(a):t | a + t", &["C(a)[`q`]:t", "C(a)[`r`]:t"]),
            ("y ~ mul(x, t) | t", &["mul(t, x)"]),
        ] {
            assert_eq!(full_rank(source), expected, "{source}");
        }
    }

    #[test]
    fn varying_slopes_absorb_products_of_their_group_with_one_loading() {
        for (source, expected) in [
            ("y ~ (x + t)*C(a) | a[x, t]", &[][..]),
            // Without an intercept, the group itself isn't absorbed
            ("y ~ x*C(a) | a[[x]]", &["1", "C(a)[`q`]", "C(a)[`r`]"]),
            ("y ~ x:t | a[x, t]", &["t:x"]),
            ("y ~ x:t | t[x]", &[]),
            ("y ~ C(b):x - 1 | a[x]", &["C(b)[`v`]:x"]),
        ] {
            assert_eq!(full_rank(source), expected, "{source}");
        }
    }

    #[test]
    fn prediction_keeps_the_selected_columns() {
        let model = fit("y ~ C(a)", ColumnSelection::FullRank);
        let input = polars::df!("y" => [1.0], "a" => ["q"]).unwrap();
        assert_eq!(
            columns(&model.transform(&input).unwrap(), Role::Independent),
            ["1", "C(a)[`q`]", "C(a)[`r`]"]
        );
    }

    #[test]
    fn fixed_effects_do_not_affect_dependent_columns() {
        let model = fit("C(a) ~ x | a", ColumnSelection::FullRank);
        assert_eq!(
            columns(&model, Role::Dependent),
            ["C(a)[`p`]", "C(a)[`q`]", "C(a)[`r`]"]
        );
    }

    #[test]
    fn fixed_effects_do_not_affect_child_formulas() {
        let model = fit("y ~ x + [y ~ C(a)] | a", ColumnSelection::FullRank);
        let children = model.children(Role::Independent);
        assert_eq!(
            columns(children.iter().next().unwrap(), Role::Independent),
            ["1", "C(a)[`q`]", "C(a)[`r`]"]
        );
    }
}
